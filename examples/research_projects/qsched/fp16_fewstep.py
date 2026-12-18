"""FP16 SDXL-Turbo few-step evaluation, keeping the model frozen."""

import argparse
import gc
import json
import shutil
import signal
import time
import traceback
from pathlib import Path

import torch
from backend import environment, gpu_process_ids
from data import splits
from distribution import score_stage
from experiment import measure_stage, save_summary
from fp16_metrics import FewStepMetrics
from fp16_schedule import FewStepSchedule
from protocol import GPUContentionError, digest, require_single_gpu_process, write_json
from runtime import guard, image_call, load_pipeline, selected_device


def baseline_programs():
    return {f"fp16_{steps}": ("fp16", FewStepSchedule.ones(steps)) for steps in (4, 3, 2, 1)}


def direct_gpu_guard():
    """Check CUDA process IDs in-process using the NVML API behind nvidia-smi."""
    try:
        import pynvml
    except ImportError:
        return guard, "nvidia-smi"
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(selected_device())

    def processes():
        return [proc.pid for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)]

    if sorted(processes()) != sorted(gpu_process_ids()):
        raise GPUContentionError("GPU process inventory changed when verifying NVML")

    def check():
        require_single_gpu_process(processes())

    check()
    return check, "NVML"


def evaluate(stage, programs, pipe, config, parts, root, deadline, replay=None):
    cases = parts[stage if stage != "methods" else "validation"]
    target = root / stage
    metrics = FewStepMetrics()
    check_gpu, check_name = direct_gpu_guard() if stage in ("methods", "test") else (guard, "nvidia-smi")
    print(f"{stage} process checks use {check_name}", flush=True)

    def generate(pipe, config, cases, program, callback=None):
        if callback is None:
            return image_call(pipe, config, cases, program)
        calls = []
        with_unet_count = pipe.unet.register_forward_pre_hook(lambda *_: calls.append(1))
        try:
            images = image_call(pipe, config, cases, program, callback)
        finally:
            with_unet_count.remove()
        if len(calls) != len(program.sample):
            raise RuntimeError(f"Expected {len(program.sample)} actual UNet calls, observed {len(calls)}")
        return images

    results = measure_stage(
        stage,
        programs,
        {"fp16": pipe},
        config,
        cases,
        parts["calibration"][0],
        metrics,
        target,
        deadline,
        generate=generate,
        checkpoint_images=stage == "test",
        replay=replay,
        gpu_guard=check_gpu,
    )
    aq = metrics.jaq.aq_checkpoint
    hps = metrics.jaq.hps_checkpoint
    write_json(target / "gpu_contention_check.json", {"method": check_name})
    write_json(target / "metric_assets.json", {"aq_sha256": digest(aq), "hpsv2_1_sha256": digest(hps)})
    del metrics
    gc.collect()
    torch.cuda.empty_cache()
    if stage != "smoke":
        references = Path("outputs/preparation/references") / ("validation" if stage == "methods" else stage)
        score_stage(results, references, cases, target, deadline)
    save_summary(target, results)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("baseline", "methods", "test"), default="baseline")
    parser.add_argument("--previous", type=Path)
    parser.add_argument(
        "--test-from", type=Path, help="Resume complete paired prompts from a prior test on the same GPU"
    )
    parser.add_argument(
        "--prior-attempt", type=Path, help="Count additional GPU time spent on an interrupted methods run"
    )
    parser.add_argument("--calibration-from", type=Path, help="Reuse a verified completed FP16 calibration search")
    parser.add_argument("--smoke-from", type=Path, help="Reuse prior smoke from the same model and GPU")
    args = parser.parse_args()
    if args.stage != "baseline" and args.previous is None:
        parser.error("--previous is required for methods or test")
    if args.test_from and args.stage != "test":
        parser.error("--test-from is only valid for test")
    if args.prior_attempt and not args.calibration_from:
        parser.error("--prior-attempt requires --calibration-from")
    if args.calibration_from and args.stage != "methods":
        parser.error("--calibration-from is only valid for methods")
    if args.smoke_from and args.stage != "baseline":
        parser.error("--smoke-from is only valid for a baseline")
    config = json.loads(Path("config.json").read_text())
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output / "source").mkdir()
    for file in (
        *Path(".").glob("fp16_*.py"),
        *(
            Path(n)
            for n in (
                "experiment.py",
                "schedule.py",
                "runtime.py",
                "metrics.py",
                "official_jaq.py",
                "distribution.py",
            )
        ),
    ):
        shutil.copy2(file, output / "source" / file.name)
    parts = splits(config)
    write_json(output / "splits.json", parts)
    gpu = selected_device()
    env = environment()
    prev = None
    if args.previous:
        prev = json.loads((args.previous / "metadata.json").read_text())
        required = "baseline" if args.stage == "methods" else "methods"
        if prev["status"] != "complete" or prev["stage"] != required:
            raise ValueError(f"Expected completed {required} results")
        if prev["config"] != config:
            raise ValueError("Previous configuration differs")
        if prev["gpu_uuid"] != gpu and not args.calibration_from:
            raise ValueError("GPU differs")
        for key in ("gpu", "capability", "torch_cuda", "thread_env"):
            if env[key] != prev["environment"][key]:
                raise ValueError(f"GPU model or runtime changed at {key}")
        for key in ("versions", "compiler", "git_sha"):
            if env[key] != prev["environment"][key]:
                raise ValueError(f"Runtime changed at {key}")
        if parts != json.loads((args.previous / "splits.json").read_text()):
            raise ValueError("Saved split differs")
    state = {
        "gpu_uuid": gpu,
        "status": "running",
        "config": config,
        "stage": args.stage,
        "previous": str(args.previous.resolve()) if args.previous else None,
        "environment": env,
        "timing": "Eager FP16, batch one; CUDA-synchronized full pipeline. Stock VAE stability upcast.",
        "rng": "Fresh CPU Generator, seed 42 per sample. Same RNG stream for initial and subsequent noises across paired methods.",
    }
    interrupted_seconds = 0
    if args.smoke_from:
        source = args.smoke_from
        original = json.loads((source / "metadata.json").read_text())
        if original["gpu_uuid"] != gpu or original["config"] != config:
            raise ValueError("Prior smoke used a different GPU or config")
        if any(original["environment"][key] != env[key] for key in ("versions", "compiler", "git_sha")):
            raise ValueError("Prior smoke used a different model environment")
        if digest(source / "splits.json") != digest(output / "splits.json"):
            raise ValueError("Prior smoke used different data")
        for name in ("runtime.py", "schedule.py", "fp16_schedule.py", "metrics.py", "fp16_metrics.py"):
            if digest(source / "source" / name) != digest(Path(name)):
                raise ValueError(f"Prior smoke used a different {name}")
        audited = json.loads((source / "smoke" / "paired_audit.json").read_text())
        if audited["timed_calls"] != config["smoke_count"] * config["latency_repeats"] * 4:
            raise ValueError("Prior smoke was incomplete")
        if (source / "external_interruption.json").is_file():
            incident = json.loads((source / "external_interruption.json").read_text())
            interrupted_seconds = incident["approximate_gpu_session_seconds"]
        else:
            interrupted_seconds = original["gpu_session_seconds"]
        state["smoke_source"] = str(source.resolve())
        state["previous_attempt_gpu_seconds"] = interrupted_seconds
    if args.calibration_from:
        source = args.calibration_from
        original = json.loads((source / "metadata.json").read_text())
        if original["stage"] != "methods" or original["config"] != config:
            raise ValueError("Calibration used a different config")
        if digest(source / "splits.json") != digest(output / "splits.json"):
            raise ValueError("Calibration used different data")
        for name in ("runtime.py", "schedule.py", "fp16_schedule.py", "fp16_metrics.py"):
            if digest(source / "source" / name) != digest(Path(name)):
                raise ValueError(f"Calibration used a different {name}")
        interrupted_seconds += original["gpu_session_seconds"]
        if args.prior_attempt:
            prior = json.loads((args.prior_attempt / "metadata.json").read_text())
            if prior["stage"] != "methods" or prior["config"] != config:
                raise ValueError("Additional attempt has different config")
            spent = prior.get("gpu_session_seconds")
            if spent is None:
                incident = json.loads((args.prior_attempt / "external_interruption.json").read_text())
                spent = incident["approximate_gpu_session_seconds"]
            interrupted_seconds += spent
            state["additional_attempt_gpu_seconds"] = spent
        state["calibration_source"] = str(source.resolve())
        state["previous_attempt_gpu_seconds"] = interrupted_seconds
    if args.test_from:
        replay = args.test_from
        original = json.loads((replay / "metadata.json").read_text())
        if original["stage"] != "test" or original["gpu_uuid"] != gpu or original["config"] != config:
            raise ValueError("Test checkpoint uses different GPU or configuration")
        if (replay / "splits.json").read_bytes() != (output / "splits.json").read_bytes():
            raise ValueError("Test checkpoint uses different data")
        if digest(replay / "selection.json") != digest(args.previous / "selection.json"):
            raise ValueError("Test checkpoint uses a different shortlist")
        state["test_checkpoint_source"] = str(replay.resolve())
        state["previous_attempt_gpu_seconds"] = original.get("gpu_session_seconds", 0)
    write_json(output / "metadata.json", state)
    start = time.monotonic()
    prior_seconds = interrupted_seconds
    if args.stage == "methods":
        prior_seconds += prev["gpu_session_seconds"] + prev.get("previous_attempt_gpu_seconds", 0)
    budget = 3 * 3600
    if args.stage == "test":
        frozen = json.loads((args.previous / "selection.json").read_text())
        estimated = frozen["estimated_test_generation_seconds"]
        budget = max(budget, 3 * estimated + 1800)
        state["estimated_test_generation_seconds"] = estimated
    state["budget_seconds"] = budget
    state["prior_budget_seconds"] = prior_seconds

    def deadline():
        if time.monotonic() - start + prior_seconds >= budget:
            raise TimeoutError("FP16 GPU session budget reached")

    try:
        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        pipe = load_pipeline(config, "fp16", False, output)
        guard()
        programs = baseline_programs()
        if args.stage == "baseline":
            write_json(output / "parameters.json", {k: v.to_dict() for k, (_, v) in programs.items()})
            if args.smoke_from:
                shutil.copytree(args.smoke_from / "smoke", output / "smoke")
            else:
                evaluate("smoke", programs, pipe, config, parts, output, deadline)
            evaluate("validation", programs, pipe, config, parts, output, deadline)
        else:
            from fp16_methods import run_methods, run_test

            if args.stage == "methods":
                run_methods(programs, pipe, config, parts, output, deadline, evaluate, args.calibration_from)
            else:
                run_test(programs, pipe, config, parts, output, args.previous, deadline, evaluate, args.test_from)
        state["status"] = "complete"
    except KeyboardInterrupt:
        state["status"] = "cancelled"
        raise
    except Exception:
        state["status"] = "failed"
        state["error"] = traceback.format_exc()
        raise
    finally:
        state["gpu_session_seconds"] = time.monotonic() - start
        write_json(output / "metadata.json", state)
        from fp16_report import render

        render(output)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except GPUContentionError:
        raise SystemExit(75)
