import argparse
import csv
import gc
import hashlib
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from backend import call_kwargs, environment, gpu_process_ids, load_pipeline, profile_fp8
from protocol import (
    GPUContentionError,
    digest,
    require_single_gpu_process,
    reserved_method,
    select_cases,
    validate_config,
    validate_manifest,
    write_json,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", default="data/parti_manifest.json")
    parser.add_argument("--split", choices=["debug", "initial", "formal"], default="debug")
    parser.add_argument("--group", choices=["A", "B", "C", "D"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--require-idle-gpu", action="store_true")
    args = parser.parse_args()
    reserved_method(args.group)
    config = json.loads(Path(args.config).read_text())
    validate_config(config)
    if config["model_revision"] in ("main", "master"):
        raise ValueError("Run prepare.py first to pin the model revision")
    manifest = json.loads(Path(args.manifest).read_text())
    validate_manifest(manifest)
    cases = select_cases(manifest["splits"], args.split, config["seeds"], args.limit)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    (out / "images").mkdir()
    (out / "source").mkdir()
    source_files = ("run.py", "backend.py", "protocol.py", "env.sh", "environment.lock.txt", "toolchain.lock.txt")
    source_hashes = {}
    for name in source_files:
        original = Path(__file__).resolve().parent / name
        source_hashes[name] = digest(original)
        shutil.copy2(original, out / "source" / name)
    metadata = {
        "status": "started",
        "group": args.group,
        "config": config,
        "split": args.split,
        "limit": args.limit,
        "expected_cases": len(cases),
        "manifest_sha256": digest(args.manifest),
        "source_sha256": source_hashes,
        "environment": environment(),
        "timing_scope": "full pipeline including text encoding, denoising, VAE, PIL conversion; excludes downloads/loading/compilation/profiling/PNG saving",
        "shared_gpu": True,
        "require_idle_gpu": args.require_idle_gpu,
        "gpu_guard_scope": "process count after loading and before/after each timed call; no scheduler reservation",
    }
    write_json(out / "metadata.json", metadata)
    write_json(out / "manifest.json", manifest)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    try:
        start = time.perf_counter()
        pipe, inventory = load_pipeline(config, args.group)
        if args.require_idle_gpu:
            require_single_gpu_process(gpu_process_ids())
        metadata["load_seconds_excluded"] = time.perf_counter() - start
        metadata["scheduler"] = dict(pipe.scheduler.config)
        metadata["scheduler_class"] = type(pipe.scheduler).__name__
        write_json(out / "linear_inventory.json", inventory)
        warm_case = {**manifest["splits"]["calibration"][0], "seed": config["seeds"][0]}
        with torch.no_grad():
            for _ in range(config["warmup"]):
                pipe(**call_kwargs(config, warm_case))
            torch.cuda.synchronize()
            if args.group == "B":
                profile_fp8(lambda: pipe(**call_kwargs(config, warm_case)), out, expect_compiled=config["compile"])
                metadata["fp8_compute_verified"] = True
            cleanup_start = time.perf_counter()
            collected = gc.collect()
            torch.cuda.synchronize()
            metadata["pre_measurement_cleanup"] = {
                "collected_objects": collected,
                "seconds_excluded": time.perf_counter() - cleanup_start,
            }
            with (
                (out / "records.jsonl").open("w") as records_file,
                (out / "latency.csv").open("w", newline="") as csv_file,
            ):
                writer = None
                for case in cases:
                    hashes = []
                    for repeat in range(config["repeats"]):
                        kwargs = call_kwargs(config, case)
                        before_pids = gpu_process_ids() if args.require_idle_gpu else None
                        if args.require_idle_gpu:
                            require_single_gpu_process(before_pids)
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        start = time.perf_counter()
                        image = pipe(**kwargs).images[0]
                        torch.cuda.synchronize()
                        latency = time.perf_counter() - start
                        after_pids = gpu_process_ids() if args.require_idle_gpu else None
                        if args.require_idle_gpu:
                            require_single_gpu_process(after_pids)
                        pixels = np.asarray(image)
                        if pixels.max() == 0:
                            raise RuntimeError(f"All-black image at {case['id']}/{case['seed']}")
                        image_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
                        hashes.append(image_hash)
                        name = f"{case['id']}_seed{case['seed']}_r{repeat}.png"
                        row = {
                            **case,
                            "repeat": repeat,
                            "latency_s": latency,
                            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                            "image": f"images/{name}",
                            "pixel_sha256": image_hash,
                            "gpu_process_count_before": len(before_pids) if before_pids is not None else None,
                            "gpu_process_count_after": len(after_pids) if after_pids is not None else None,
                        }
                        image.save(out / row["image"])
                        records_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                        records_file.flush()
                        if writer is None:
                            writer = csv.DictWriter(csv_file, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        csv_file.flush()
                    print(
                        f"{args.group} {case['id']} seed={case['seed']} repeats_identical={len(set(hashes)) == 1}",
                        flush=True,
                    )
        metadata["status"] = "complete"
        if args.require_idle_gpu:
            require_single_gpu_process(gpu_process_ids())
            metadata["shared_gpu"] = False
        metadata["environment_after"] = environment()
    except Exception:
        metadata["status"] = "failed"
        metadata["error"] = traceback.format_exc()
        raise
    finally:
        write_json(out / "metadata.json", metadata)


if __name__ == "__main__":
    try:
        main()
    except GPUContentionError as error:
        print(str(error), file=sys.stderr)
        sys.exit(75)
