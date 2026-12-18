"""SD3 paired baselines and time-limited interface probes."""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import signal
import subprocess
import time
import traceback
from collections import defaultdict
from pathlib import Path

import torch
from diagnose import compiler_counters
from protocol import GPUContentionError
from sd3_runtime import (
    claim_idle_gpu,
    compiler_activity,
    generation_kwargs,
    load_pipeline,
    local_asset,
    profile_components,
    summarize,
    write_csv,
    write_json,
)

from diffusers import FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel


ROOT = Path(__file__).resolve().parent
PREP = ROOT / "outputs" / "preparation"
BASE_MODES = ("eager", "compiled")


def load_json(path):
    return json.loads(Path(path).read_text())


def scheduler_evidence(scheduler, steps, device="cpu"):
    scheduler.set_timesteps(steps, device=device)
    return {
        "class": type(scheduler).__name__,
        "config": dict(scheduler.config),
        "shift": scheduler.shift,
        "timesteps": scheduler.timesteps.tolist(),
        "sigmas": scheduler.sigmas.tolist(),
    }


def inventory(config):
    snapshot = local_asset(config, "model_index.json").parent
    assets = {}
    for name in ("transformer", "text_encoder", "text_encoder_2", "text_encoder_3", "vae"):
        directory = snapshot / name
        paths = sorted(directory.glob("*.safetensors"))
        if not paths or not all(path.is_file() for path in paths):
            raise FileNotFoundError(f"Missing cached FP16 pipeline inputs in {directory}")
        assets[name] = [{"name": path.name, "bytes": path.stat().st_size} for path in paths]
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(
        load_json(local_asset(config, "scheduler/scheduler_config.json"))
    )
    return {
        "status": "inventory_only",
        "config": config,
        "model_snapshot": str(snapshot),
        "assets": assets,
        "scheduler": scheduler_evidence(scheduler, config["steps"]),
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("diffusers", "torch", "transformers", "accelerate", "pytorch-fid", "lpips", "nvidia-ml-py")
        },
        "sd3_transformer_cache_method": hasattr(SD3Transformer2DModel, "enable_cache"),
        "sd3_transformer_source": inspect.getfile(SD3Transformer2DModel),
        "gpu_inventory": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu", "--format=csv,noheader"],
            text=True,
        ).splitlines(),
        "compute_process_inventory": subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"], text=True
        ).splitlines(),
    }


class Budget:
    def __init__(self, seconds):
        self.seconds = seconds
        self.ends = None

    def __enter__(self):
        self.ends = time.monotonic() + self.seconds
        signal.setitimer(signal.ITIMER_REAL, self.seconds)
        return self

    def __exit__(self, *_):
        signal.setitimer(signal.ITIMER_REAL, 0)

    def check(self):
        if self.ends is not None and time.monotonic() >= self.ends:
            raise TimeoutError("Phase GPU budget reached")


def baseline(pipe, config, cases, out, guard, budget):
    warm = cases[0]
    timings, records, profiles = [], defaultdict(list), []
    transformer = pipe.transformer
    compiled_impl = None
    for mode in BASE_MODES:
        budget.check()
        initial = compiler_counters()
        if mode == "compiled":
            transformer.compile(mode=config["compile_mode"], fullgraph=config["fullgraph"])
            compiled_impl = transformer._compiled_call_impl
            write_json(out / "compiled_options.json", compiled_impl.get_compiler_config())
        start = time.monotonic()
        for _ in range(config["warmup"]):
            guard()
            pipe(**generation_kwargs(config, warm))
            torch.cuda.synchronize()
            guard()
            budget.check()
        timings.append(
            {
                "mode": mode,
                "warmup_wall_s": time.monotonic() - start,
                "compiler_before": initial,
                "compiler_after": compiler_counters(),
            }
        )
        write_json(out / "warmup.json", timings)
        if mode == "compiled":
            write_json(
                out / "observed_schedule.json",
                {
                    "shift": pipe.scheduler.shift,
                    "config": dict(pipe.scheduler.config),
                    "sigmas": pipe.scheduler.sigmas.tolist(),
                    "timesteps": pipe.scheduler.timesteps.tolist(),
                },
            )
        print(f"{mode} baseline warmed", flush=True)

    out_images = out / "images"
    for mode in BASE_MODES:
        (out_images / mode).mkdir(parents=True)
    with (out / "baseline_calls.jsonl").open("w") as log:
        for i, case in enumerate(cases):
            images = {}
            for repeat in range(config["repeats"]):
                order = BASE_MODES[:: 1 if (i + repeat) % 2 == 0 else -1]
                for position, mode in enumerate(order):
                    transformer._compiled_call_impl = compiled_impl if mode == "compiled" else None
                    budget.check()
                    guard()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    before = compiler_counters()
                    t0 = time.perf_counter_ns()
                    image = pipe(**generation_kwargs(config, case)).images[0]
                    torch.cuda.synchronize()
                    ms = (time.perf_counter_ns() - t0) / 1e6
                    peak = torch.cuda.max_memory_allocated()
                    after = compiler_counters()
                    guard()
                    row = {
                        "mode": mode,
                        "case": case["id"],
                        "seed": case["seed"],
                        "repeat": repeat,
                        "position": position,
                        "latency_ms": ms,
                        "peak_mib": peak / 2**20,
                        "compiler_delta": compiler_activity(before, after),
                        "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                    }
                    records[mode].append(row)
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                    if repeat == 0:
                        images[mode] = image
            for mode, img in images.items():
                img.save(out_images / mode / f"{case['id']}.png")
            print(f"smoke timing {i + 1}/{len(cases)}", flush=True)

    rows = []
    eager_ms = summarize([r["latency_ms"] for r in records["eager"]])["mean_ms"]
    compiled_ms = summarize([r["latency_ms"] for r in records["compiled"]])["mean_ms"]
    for mode in BASE_MODES:
        subset = records[mode]
        stats = summarize([r["latency_ms"] for r in subset])
        rows.append(
            {
                "mode": mode,
                **stats,
                "speedup_vs_eager": eager_ms / stats["mean_ms"],
                "speedup_vs_compiled": compiled_ms / stats["mean_ms"],
                "peak_mib": max(r["peak_mib"] for r in subset),
                "timed_compile_changes": sum(bool(r["compiler_delta"]) for r in subset),
                "steps": config["steps"],
                "cfg": config["guidance_scale"],
            }
        )
    write_csv(out / "baseline_smoke.csv", rows)
    write_json(out / "baseline_summary.json", rows)
    for mode in BASE_MODES:
        budget.check()
        transformer._compiled_call_impl = compiled_impl if mode == "compiled" else None
        profiles.extend(profile_components(pipe, config, warm, guard, mode))
        write_csv(out / "profiling_breakdown.csv", profiles)
    transformer._compiled_call_impl = None
    return rows, profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("both", "baseline", "probes"), default="both")
    parser.add_argument("--baseline-from", type=Path, help="Completed Phase 0 data for a separate probe run")
    options = parser.parse_args()
    config = load_json(ROOT / "config.json")
    if options.inventory:
        write_json(ROOT / "environment.json", inventory(config))
        return
    if options.output is None:
        parser.error("--output is required")
    if options.stage == "probes" and options.baseline_from is None:
        parser.error("--baseline-from is required for a probe-only continuation")
    out = options.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    metadata = {"status": "running", "stage": options.stage, "config": config}
    write_json(out / "metadata.json", metadata)
    started = time.monotonic()
    try:
        manifest = load_json(PREP / "manifest.json")
        cases = manifest["smoke"]
        if len(cases) != 12:
            raise ValueError("Expected 12 smoke prompts")
        write_json(out / "dataset_manifest.json", manifest)
        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        guard, env = claim_idle_gpu()
        metadata["gpu_uuid"] = env["cuda_visible_devices"]
        write_json(out / "metadata.json", metadata)
        if options.baseline_from is not None:
            earlier = load_json(options.baseline_from / "environment.json")
            for key in ("cuda_visible_devices", "versions", "git_sha", "torch_cuda"):
                if env[key] != earlier[key]:
                    raise ValueError(f"Probe-only continuation differs at {key}")
        budget_s = config["probe_budget_s"] if options.stage == "probes" else config["initial_budget_s"]
        with Budget(budget_s) as budget:
            pipe = load_pipeline(config)
            evidence = inventory(config)
            evidence.update(env)
            evidence["status"] = "pinned_gpu_session"
            evidence["scheduler"] = scheduler_evidence(pipe.scheduler, config["steps"], "cuda")
            evidence["transformer_blocks"] = len(pipe.transformer.transformer_blocks)
            evidence["transformer_dtype"] = str(pipe.transformer.dtype)
            write_json(out / "environment.json", evidence)
            if options.stage != "probes":
                rows, profile = baseline(pipe, config, cases, out, guard, budget)
                from data_quality import score_saved_images

                def check_scoring():
                    budget.check()
                    guard()

                quality = score_saved_images(
                    out, cases, BASE_MODES, "compiled", PREP / "references" / "smoke", check_scoring
                )
                for row in rows:
                    row.update(quality[row["mode"]])
                write_csv(out / "baseline_smoke.csv", rows)
                write_json(out / "baseline_summary.json", rows)
                metadata["phase0"] = "complete"
                metadata["phase0_gpu_session_seconds"] = time.monotonic() - started
                write_json(out / "metadata.json", metadata)
            else:
                rows = load_json(options.baseline_from / "baseline_summary.json")
                profile = None
        if options.stage != "baseline":
            from probe_interfaces import run_probes
            from probe_report import write_probe_report

            probe_started = time.monotonic()
            probe_budget = config["probe_budget_s"]
            try:
                with Budget(probe_budget) as budget:
                    run_probes(pipe, cases[:2], out, guard, budget.ends)
                metadata["phase0_5"] = "complete"
            except TimeoutError as exc:
                metadata["phase0_5"] = "timed_out"
                metadata["phase0_5_error"] = str(exc)
            finally:
                metadata["phase0_5_gpu_session_seconds"] = time.monotonic() - probe_started
                write_probe_report(out, rows, profile, options.baseline_from)
        metadata["status"] = "complete"
    except (TimeoutError, GPUContentionError) as exc:
        metadata.update(status="interrupted", error=str(exc))
        raise
    except KeyboardInterrupt:
        metadata["status"] = "cancelled"
        raise
    except Exception:
        metadata.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        metadata["gpu_session_seconds"] = time.monotonic() - started
        write_json(out / "metadata.json", metadata)


def on_budget(_signal, _frame):
    raise TimeoutError("Phase GPU budget reached")


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, on_budget)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except GPUContentionError:
        raise SystemExit(75)
