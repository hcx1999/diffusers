"""Direct rerun of the released SDXL-Turbo W4A4 scheduler and quantizer."""

import argparse
import importlib
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from backend import environment
from data import splits
from distribution import score_stage
from experiment import BASE, measure_stage, save_summary
from huggingface_hub import hf_hub_download
from metrics import ImageMetrics, panel
from protocol import GPUContentionError, digest, write_json
from report import render
from runtime import guard, image_call, selected_device
from schedule import Schedule

from diffusers import StableDiffusionXLPipeline


PROJECT = Path(__file__).resolve().parents[4]
UPSTREAM = PROJECT / "references" / "q-sched" / "src"


def official_cases(config):
    metadata = Path(
        hf_hub_download(
            "playgroundai/MJHQ-30K",
            "meta_data.json",
            repo_type="dataset",
            revision=config["benchmark_revision"],
            local_files_only=True,
        )
    )
    rows = json.loads(metadata.read_text())
    ids = list(rows)
    random.Random(0).shuffle(ids)
    return [
        {"id": key, "prompt": rows[key]["prompt"], "category": rows[key]["category"], "seed": 42}
        for key in sorted(ids[:5000])
    ]


def load_upstream():
    sys.path.append(str(UPSTREAM))
    evaluate = importlib.import_module("eval_dataset")
    scheduler = importlib.import_module("sdxl_turbo.scheduling_euler_ancestral_discrete")

    class ReleasedScheduler(scheduler.EulerAncestralDiscreteScheduler):
        @property
        def program(self):
            return self._program

        @program.setter
        def program(self, value):
            if value.timesteps is not None:
                raise ValueError("The released Euler scheduler uses default trailing timesteps")
            self._program = value
            self.sample_coeff = torch.tensor(value.sample, dtype=torch.float32)
            self.model_coeff = torch.tensor(value.model, dtype=torch.float32)

    return evaluate.quantize_pipe, ReleasedScheduler


def load_model(config, device, precision, quantize, scheduler):
    pipe = StableDiffusionXLPipeline.from_pretrained(
        config["model"],
        revision=config["revision"],
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
        add_watermarker=False,
    ).to(device)
    pipe.scheduler = scheduler(
        beta_end=0.012,
        beta_schedule="scaled_linear",
        beta_start=0.00085,
        num_train_timesteps=1000,
        prediction_type="epsilon",
        steps_offset=1,
        timestep_spacing="trailing",
        trained_betas=None,
    )
    pipe.set_progress_bar_config(disable=True)
    pipe.unet.eval().requires_grad_(False)
    return quantize(pipe, SimpleNamespace(quant_type=precision, quantized_modules=["unet"]))


def paired_cuda_rng(cases):
    """Advance the release's seed-42 CUDA sequence once per case."""
    test_ids = {c["id"] for c in cases}
    stream = torch.Generator(device="cuda").manual_seed(42)
    last_id = None
    before = None

    def generate(pipe, config, batch, program, callback=None):
        nonlocal last_id, before
        case = batch[0]
        if case["id"] not in test_ids:
            generator = torch.Generator(device="cuda").manual_seed(42)
        elif case["id"] != last_id:
            last_id = case["id"]
            before = stream.get_state()
            generator = stream
        else:
            generator = torch.Generator(device="cuda").set_state(before)
        pipe.scheduler.program = program
        return pipe(
            prompt=[case["prompt"]],
            num_inference_steps=4,
            guidance_scale=0.0,
            generator=generator,
            height=config["size"],
            width=config["size"],
            callback_on_step_end=callback,
        ).images

    return generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, choices=range(1, 5001), metavar="1..5000", default=12)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--w4a8-calibration", type=Path)
    parser.add_argument("--cpu-probe", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path("config.json").read_text())
    cases = official_cases(config)[: args.count]
    if args.references is not None and any(not (args.references / f"{c['id']}.jpg").is_file() for c in cases):
        parser.error("The FID reference directory does not contain every selected MJHQ image")
    identity = Schedule.ones(4)
    # scripts/collect_images.sh uses these values and eval_dataset.py:474–475
    # interpolates in command-line max -> start order.
    precision = "w4a4"
    compensated = "release_w4a4_4"
    release = Schedule.linear((1.012, 0.967, 0.955, 1.099), 4)
    if args.w4a8_calibration is not None:
        directory = args.w4a8_calibration
        calibration = json.loads((directory / "metadata.json").read_text())
        if calibration["status"] != "complete" or calibration["config"] != config:
            parser.error("W4A8 evaluation requires completed calibration on the same configuration")
        saved = json.loads((directory / "best.json").read_text())
        # The grid is computed in float32, so its representation of 1.2
        # lies slightly above the decimal limit used by Schedule.
        def grid_values(key):
            values = saved[key]
            if any(not 0.8 - 1e-6 <= x <= 1.2 + 1e-6 for x in values):
                raise ValueError("Saved endpoint grid coefficients are out of range")
            return tuple(min(1.2, max(0.8, x)) for x in values)

        release = Schedule(grid_values("sample"), grid_values("model"))
        precision, compensated = "w4a8", "qsched_w4a8_4"
    programs = {BASE: ("fp16", identity), f"{precision}_4": (precision, identity), compensated: (precision, release)}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "cases.json", cases)
    write_json(args.output / "parameters.json", {name: p.to_dict() for name, (_, p) in programs.items()})
    start = time.monotonic()
    device = "cpu" if args.cpu_probe else "cuda"
    state = {
        "status": "running",
        "gpu_uuid": selected_device() if device == "cuda" else "CPU probe",
        "device": device,
        "config": config,
        "protocol": (
            "Released collect_images.sh W4A4 settings. Sequential seed-42 CUDA RNG, paired across arms. Current runtime."
            if device == "cuda"
            else "Released settings, CPU integration probe with a single fixed seed."
        ),
        "official_code_sha256": {
            name: digest(UPSTREAM / name)
            for name in ("eval_dataset.py", "w4a4_config.py", "sdxl_turbo/scheduling_euler_ancestral_discrete.py")
        },
        "cases": len(cases),
    }
    if args.w4a8_calibration is not None:
        state["protocol"] = (
            "W4A8 with saved preference-JAQ endpoint calibration and fixed sequential seed-42 CUDA RNG."
        )
        state["calibration_source"] = str(args.w4a8_calibration.resolve())
        state["calibration_best_sha256"] = digest(args.w4a8_calibration / "best.json")
    if device == "cuda":
        state["environment"] = environment()
    write_json(args.output / "metadata.json", state)

    def deadline():
        if time.monotonic() - start >= config["gpu_budget_hours"] * 3600:
            raise TimeoutError("GPU time budget reached")

    try:
        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        quantize, scheduler = load_upstream()
        if args.cpu_probe:
            images = []
            for p in ("fp16", precision):
                pipe = load_model(config, device, p, quantize, scheduler)
                for name, (group, program) in programs.items():
                    if group == p:
                        image = image_call(pipe, config, cases[:1], program)[0]
                        image.save(args.output / f"{name}.png")
                        images.append((name, image))
                        print(f"{name}: {image.size}", flush=True)
                del pipe
            panel(images, args.output / "comparison.png")
        else:
            pipes = {p: load_model(config, device, p, quantize, scheduler) for p in ("fp16", precision)}
            guard()
            warm = splits(config)["calibration"][0]
            stage = args.output / "test"
            summary = measure_stage(
                "released",
                programs,
                pipes,
                config,
                cases,
                warm,
                ImageMetrics(),
                stage,
                deadline,
                generate=paired_cuda_rng(cases),
            )
            if args.references is not None:
                score_stage(summary, args.references, cases, stage, deadline)
                save_summary(stage, summary)
        state["status"] = "complete"
    except Exception as error:
        state["status"] = "failed"
        state["error"] = str(error)
        raise
    finally:
        state["gpu_session_seconds"] = time.monotonic() - start if device == "cuda" else 0
        write_json(args.output / "metadata.json", state)
        if device == "cuda":
            render(args.output)


if __name__ == "__main__":
    try:
        main()
    except GPUContentionError:
        raise SystemExit(75)
