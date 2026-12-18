"""Score a complete, paired held-out image checkpoint without timing new generations."""

import argparse
import gc
import json
import shutil
import signal
import time
import traceback
from collections import defaultdict
from pathlib import Path

import torch
from backend import environment
from distribution import score_stage
from experiment import finalize_stage, replay_calls, save_summary
from fp16_audit import audit
from fp16_fewstep import direct_gpu_guard
from fp16_metrics import FewStepMetrics
from fp16_report import render
from protocol import GPUContentionError, digest, write_json
from runtime import selected_device


def load_json(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generation", type=Path, required=True)
    args = parser.parse_args()
    source, out = args.generation, args.output
    original = load_json(source / "metadata.json")
    if original["stage"] != "test" or original["status"] not in ("failed", "cancelled", "complete"):
        raise ValueError("Expected a finished or interrupted held-out run")
    selection = load_json(source / "selection.json")
    if digest(source / "splits.json") != selection["splits_sha256"]:
        raise ValueError("Generation split differs from the frozen shortlist")
    previous = Path(original["previous"])
    if digest(source / "selection.json") != digest(previous / "selection.json"):
        raise ValueError("Generation shortlist differs from method validation")
    if load_json(source / "parameters.json") != selection["test_parameters"]:
        raise ValueError("Generation parameters differ from the frozen shortlist")
    manifest = load_json(source / "splits.json")
    cases = manifest["test"]
    if len(cases) != original["config"]["test_count"]:
        raise ValueError("Incomplete held-out manifest")

    env = environment()
    for key in ("gpu", "capability", "versions", "torch_cuda", "compiler", "thread_env", "git_sha"):
        if env[key] != original["environment"][key]:
            raise ValueError(f"Scoring environment differs at {key}")
    target = out / "test"
    out.mkdir(parents=True, exist_ok=False)
    (target / "images").mkdir(parents=True)
    (out / "source").mkdir()
    for name in ("splits.json", "selection.json", "parameters.json"):
        shutil.copy2(source / name, out / name)
    for name in ("fp16_finalize.py", "experiment.py", "fp16_metrics.py", "fp16_audit.py"):
        shutil.copy2(Path(name), out / "source" / name)
    state = {
        **{k: v for k, v in original.items() if k != "error"},
        "status": "running",
        "generation_source": str(source.resolve()),
        "generation_gpu_session_seconds": original["gpu_session_seconds"],
        "scoring_gpu_uuid": selected_device(),
        "scoring_environment": env,
    }
    write_json(out / "metadata.json", state)
    started = time.monotonic()

    def deadline():
        if time.monotonic() - started > 3600:
            raise TimeoutError("Held-out score recovery exceeded one GPU-hour")

    try:
        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.empty((), device="cuda")
        check, check_name = direct_gpu_guard()
        names = selection["test_order"]
        repeats = original["config"]["latency_repeats"]
        src = source / "test"
        evaluations = load_json(src / "observed_denoiser_steps.json")
        if set(evaluations) != set(names):
            raise ValueError("Stored UNet call checks differ from the shortlist")
        paired = replay_calls(src, target, cases, names, repeats)
        if len(paired) != len(cases):
            raise ValueError(f"Full test requires {len(cases)} complete pairs, found {len(paired)}")
        with (src / "calls.jsonl").open() as log:
            if sum(1 for _ in log) != len(cases) * len(names) * repeats:
                raise ValueError("Unexpected number of timed records")
        shutil.copy2(src / "calls.jsonl", target / "calls.jsonl")
        shutil.copy2(src / "observed_denoiser_steps.json", target / "observed_denoiser_steps.json")
        records = defaultdict(list)
        for rows in paired.values():
            for row in rows:
                records[row["method"]].append(row)
        programs = {name: ("fp16", selection["test_parameters"][name]) for name in names}
        write_json(target / "gpu_contention_check.json", {"generation": "NVML", "scoring": check_name})

        metrics = FewStepMetrics()
        print(f"Scoring {len(cases)} prompts and {len(names)} frozen methods on {selected_device()}", flush=True)
        results = finalize_stage(programs, cases, metrics, target, deadline, records, evaluations, gpu_guard=check)
        write_json(
            target / "metric_assets.json",
            {"aq_sha256": digest(metrics.jaq.aq_checkpoint), "hpsv2_1_sha256": digest(metrics.jaq.hps_checkpoint)},
        )
        del metrics
        gc.collect()
        torch.cuda.empty_cache()
        print("Computing FID with the 500 pinned MJHQ reference images", flush=True)
        score_stage(results, Path("outputs/preparation/references/test"), cases, target, deadline)
        save_summary(target, results)
        result = audit(out, "test")
        print(f"Verified {result['timed_calls']} timed calls over {result['prompts']} paired prompts", flush=True)
        state["status"] = "complete"
    except Exception:
        state["status"] = "failed"
        state["error"] = traceback.format_exc()
        raise
    except KeyboardInterrupt:
        state["status"] = "cancelled"
        raise
    finally:
        state["gpu_session_seconds"] = time.monotonic() - started
        write_json(out / "metadata.json", state)
        render(out)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except GPUContentionError:
        raise SystemExit(75)
