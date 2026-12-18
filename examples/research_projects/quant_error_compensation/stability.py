"""Counterbalanced full-pipeline timing; deliberately never invokes a profiler."""

import argparse
import gc
import hashlib
import json
import os
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
from backend import call_kwargs, environment, gpu_process_ids, load_pipeline
from diagnose import Measurements, compiler_counters
from protocol import (
    GPUContentionError,
    digest,
    require_single_gpu_process,
    validate_config,
    validate_manifest,
    write_json,
)
from stability_protocol import make_schedule, summarize_round, validate_warmup


def compiler_snapshot(pipe):
    from torch._dynamo import config as dynamo_config

    wrapper = pipe.transformer._compiled_call_impl
    if wrapper is None or not hasattr(wrapper, "get_compiler_config"):
        raise RuntimeError("Expected an actually installed torch.compile wrapper")
    return {
        "inductor": wrapper.get_compiler_config(),
        "dynamo": {
            k: getattr(dynamo_config, k)
            for k in ("suppress_errors", "disable", "recompile_limit", "fail_on_recompile_limit_hit")
        },
        "precision": {
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
        },
    }


def config_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, required=True, choices=(1, 2, 3))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", default="data/sd3_compile.resolved.json")
    parser.add_argument("--save-all-images", action="store_true", help="Retain all paired PNGs for quality evaluation")
    args = parser.parse_args()
    c = json.loads(Path(args.config).read_text())
    validate_config(c)
    if c["family"] != "sd3" or not c["compile"] or c["model_revision"] in ("main", "master"):
        raise ValueError("Expect the pinned, compiled SD3 baseline")
    manifest = json.loads(Path("data/parti_manifest.json").read_text())
    validate_manifest(manifest)
    cases = [{**case, "seed": c["seeds"][0]} for case in manifest["splits"]["formal"][:100]]
    schedule = make_schedule(cases, 1700 + args.round)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "source").mkdir()
    (args.output / "images").mkdir()
    source_files = (
        "stability.py",
        "stability_protocol.py",
        "diagnose.py",
        "diagnostic_protocol.py",
        "backend.py",
        "protocol.py",
        "env.sh",
        "environment.lock.txt",
        "toolchain.lock.txt",
    )
    for name in source_files:
        shutil.copy2(name, args.output / "source" / name)
    write_json(args.output / "schedule.json", schedule)
    metadata = {
        "status": "started",
        "round": args.round,
        "pid": os.getpid(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "config": c,
        "environment": environment(),
        "manifest_sha256": digest("data/parti_manifest.json"),
        "source_sha256": {name: digest(name) for name in source_files},
        "schedule_sha256": digest(args.output / "schedule.json"),
        "cases": cases,
        "order_seed": 1700 + args.round,
        "compile_requested": {"mode": "default", "fullgraph": False},
        "save_all_images": args.save_all_images,
        "timing": "Full pipeline through PIL; synchronized; excludes kwargs/RNG creation, GPU queries, loads, warmup, hashing and saving; no profiler",
        "residency": "Two independently loaded full pipelines resident on one GPU; memory peaks include both",
        "project_gate": "All three valid process means must have 1-B/A >= 0.05; all tails retained",
    }
    write_json(args.output / "metadata.json", metadata)
    monitor = Measurements(args.output)
    rows, pipes = [], {}
    try:
        from torch._dynamo import config as dynamo_config
        from torch._dynamo.utils import counters

        dynamo_config.fail_on_recompile_limit_hit = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(0)
        load_order = ["A", "B"] if args.round % 2 else ["B", "A"]
        metadata["load_order"] = load_order
        for group in load_order:
            start = time.perf_counter()
            pipes[group], inventory = load_pipeline(c, group)
            require_single_gpu_process(gpu_process_ids())
            write_json(args.output / f"{group}_linear_inventory.json", inventory)
            metadata[f"{group}_load_seconds_excluded"] = time.perf_counter() - start
        configs = {group: compiler_snapshot(pipe) for group, pipe in pipes.items()}
        if configs["A"] != configs["B"]:
            raise RuntimeError("Actual A/B compiler configurations differ")
        metadata["actual_compiler"] = configs
        metadata["compiler_sha256"] = config_hash(configs["A"])
        metadata["scheduler"] = {
            g: {"class": type(p.scheduler).__name__, "config": dict(p.scheduler.config)} for g, p in pipes.items()
        }

        def scheduler_semantics(g):
            return (
                metadata["scheduler"][g]["class"],
                {k: v for k, v in metadata["scheduler"][g]["config"].items() if not k.startswith("_")},
            )

        if scheduler_semantics("A") != scheduler_semantics("B"):
            raise RuntimeError("Scheduler configurations differ")
        monitor.thread.start()
        warm = {**manifest["splits"]["calibration"][0], "seed": c["seeds"][0]}
        with torch.no_grad():
            metadata["warmup_compiler_counters"] = {}
            for group in load_order:
                before = compiler_counters()
                unimplemented_before = dict(counters["unimplemented"])
                monitor.phase = f"warmup/{group}"
                start = time.perf_counter()
                for _ in range(2):
                    pipes[group](**call_kwargs(c, warm))
                torch.cuda.synchronize()
                metadata["warmup_compiler_counters"][group] = {
                    "before": before,
                    "after": compiler_counters(),
                    "seconds_excluded": time.perf_counter() - start,
                }
                unimplemented_delta = {
                    k: v - unimplemented_before.get(k, 0)
                    for k, v in counters["unimplemented"].items()
                    if v != unimplemented_before.get(k, 0)
                }
                metadata["warmup_compiler_counters"][group]["unimplemented_delta"] = unimplemented_delta
                validate_warmup(before, compiler_counters(), unimplemented_delta)
                print(f"round{args.round} warm {group} done", flush=True)
            # Exercise switching between already compiled variants before timing.
            for group in ("A", "B", "B", "A"):
                monitor.phase = f"switch_warmup/{group}"
                pipes[group](**call_kwargs(c, warm))
            torch.cuda.synchronize()
            metadata["gc_before_timing"] = gc.collect()
            metadata["compiler_counters_before_timing"] = compiler_counters()
            write_json(args.output / "metadata.json", metadata)
            with (args.output / "records.jsonl").open("w") as f:
                for pair_index, pair in enumerate(schedule):
                    case = pair["case"]
                    for position, group in enumerate(pair["order"]):
                        kwargs = call_kwargs(c, case)
                        actual = compiler_snapshot(pipes[group])
                        if actual != configs[group]:
                            raise RuntimeError("Compiler configuration changed during experiment")
                        before_pids = gpu_process_ids()
                        require_single_gpu_process(before_pids)
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        before = compiler_counters()
                        monitor.phase = f"timed/{pair_index}/{group}"
                        start = time.perf_counter()
                        image = pipes[group](**kwargs).images[0]
                        torch.cuda.synchronize()
                        seconds = time.perf_counter() - start
                        after = compiler_counters()
                        after_pids = gpu_process_ids()
                        row = {
                            **case,
                            "group": group,
                            "pair_index": pair_index,
                            "position": position,
                            "pair_order": "".join(pair["order"]),
                            "latency_s": seconds,
                            "start_monotonic_s": start,
                            "utc": datetime.now(timezone.utc).isoformat(),
                            "compiler_sha256": config_hash(actual),
                            "compiler_delta": {
                                k: after.get(k, 0) - before.get(k, 0)
                                for k in after
                                if after.get(k, 0) != before.get(k, 0)
                            },
                            "gpu_process_count_before": len(before_pids),
                            "gpu_process_count_after": len(after_pids),
                            "peak_allocated_combined_mib": torch.cuda.max_memory_allocated() / 2**20,
                            "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                            "image": f"images/{case['id']}_{group}.png"
                            if args.save_all_images or pair_index < 2
                            else None,
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        f.flush()
                        rows.append(row)
                        require_single_gpu_process(after_pids)
                        if args.save_all_images or pair_index < 2:
                            image.save(args.output / "images" / f"{case['id']}_{group}.png")
                        del image
                    print(
                        f"round{args.round} pair {pair_index + 1}/100 {case['id']} {''.join(pair['order'])} "
                        + " ".join(f"{r['group']}={r['latency_s']:.4f}s" for r in rows[-2:]),
                        flush=True,
                    )
        summary = summarize_round(rows, cases)
        metadata["compiler_counters_after_timing"] = compiler_counters()
        metadata["actual_compiler_after"] = {g: compiler_snapshot(p) for g, p in pipes.items()}
        if metadata["actual_compiler_after"] != configs:
            raise RuntimeError("Final compiler configuration changed")
        write_json(args.output / "summary.json", summary)
        metadata["status"] = "complete"
        print(json.dumps(summary, indent=2), flush=True)
    except Exception:
        metadata["status"] = "failed"
        metadata["error"] = traceback.format_exc()
        raise
    finally:
        monitor.close()
        telemetry = [json.loads(line) for line in (args.output / "gpu_telemetry.jsonl").read_text().splitlines()]
        metadata["telemetry_errors"] = sum("error" in r for r in telemetry)
        metadata["max_observed_gpu_processes"] = max((len(r.get("compute_pids", [])) for r in telemetry), default=0)
        metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
        if metadata["max_observed_gpu_processes"] > 1:
            metadata["status"] = "failed"
            metadata["error"] = "GPU competitor observed in telemetry; preserve but invalidate this attempt"
        incomplete_telemetry = metadata["telemetry_errors"] > 0 or not telemetry
        if incomplete_telemetry and metadata["status"] == "complete":
            metadata["status"] = "failed"
            metadata["error"] = "Missing or failed GPU telemetry; attempt is inconclusive"
        write_json(args.output / "metadata.json", metadata)
        if metadata["max_observed_gpu_processes"] > 1:
            raise GPUContentionError(metadata["error"])
        if incomplete_telemetry:
            raise RuntimeError("Missing or failed GPU telemetry")


if __name__ == "__main__":
    try:
        main()
    except GPUContentionError:
        raise SystemExit(75)
