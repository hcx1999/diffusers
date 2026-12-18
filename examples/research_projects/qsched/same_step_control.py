"""Measure whether two-step quantization adds value over two-step FP16."""

import argparse
import json
import time
from pathlib import Path

import torch
from backend import environment
from data import splits
from distribution import score_stage
from experiment import BASE, measure_stage, save_summary
from metrics import ImageMetrics
from protocol import digest, write_json
from report import render
from runtime import guard, load_pipeline, selected_device
from schedule import Schedule


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    source, output = args.source.resolve(), args.output
    previous = json.loads((source / "metadata.json").read_text())
    config = previous["config"]
    current = environment()
    gpu = selected_device()
    if gpu != previous["gpu_uuid"]:
        raise ValueError("The same-step controls must run on the same GPU as the selected experiment")
    for key in ("gpu", "versions", "compiler", "thread_env", "git_sha"):
        if current[key] != previous["environment"][key]:
            raise ValueError(f"Environment mismatch for {key}")
    data = splits(config)
    if data != json.loads((source / "splits.json").read_text()):
        raise ValueError("Saved input split differs")
    backend = previous["selected_backend"]
    precision, mode = backend.rsplit("_", 1)
    saved = json.loads((source / "parameters.json").read_text())["qsched_2"]
    schedule = Schedule(tuple(saved["sample"]), tuple(saved["model"]), saved["timesteps"])
    programs = {
        BASE: ("fp16", Schedule.ones(4)),
        "fp16_2": ("fp16", Schedule.ones(2)),
        "quant_2": (precision, Schedule.ones(2)),
        "qsched_2": (precision, schedule),
    }

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "parameters.json", {name: p.to_dict() for name, (_, p) in programs.items()})
    state = {
        "status": "running",
        "gpu_uuid": gpu,
        "source": str(source),
        "purpose": "Post-validation same-step attribution check on the fixed validation split",
        "environment": current,
        "source_sha256": {
            name: digest(Path(name))
            for name in (
                "same_step_control.py",
                "experiment.py",
                "runtime.py",
                "schedule.py",
                "distribution.py",
                "metrics.py",
            )
        },
        "frozen_parameters_sha256": digest(source / "parameters.json"),
    }
    write_json(output / "metadata.json", state)
    start = time.monotonic()
    prior_seconds = previous.get("prior_gpu_session_seconds", 0) + previous.get("gpu_session_seconds", 0)

    def deadline():
        if prior_seconds + time.monotonic() - start >= config["gpu_budget_hours"] * 3600:
            raise TimeoutError("Project GPU time budget reached")

    try:
        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        pipes = {name: load_pipeline(config, name, mode == "compile", output) for name in ("fp16", precision)}
        guard()
        if mode == "compile":
            for name in pipes:
                f = f"{name}_inductor.json"
                if digest(output / f) != digest(source / backend / f):
                    raise ValueError(f"Compiler configuration differs for {name}")
        stage = output / "validation"
        scores = measure_stage(
            "same-step",
            programs,
            pipes,
            config,
            data["validation"],
            data["calibration"][0],
            ImageMetrics(),
            stage,
            deadline,
        )
        score_stage(scores, Path("outputs/preparation/references/validation"), data["validation"], stage, deadline)
        save_summary(stage, scores)
        state["status"] = "complete"
    except KeyboardInterrupt:
        state["status"] = "cancelled"
        raise
    except Exception as error:
        state["status"] = "failed"
        state["error"] = str(error)
        raise
    finally:
        state["gpu_session_seconds"] = time.monotonic() - start
        write_json(output / "metadata.json", state)
        render(output)


if __name__ == "__main__":
    main()
