"""Release-style W4A8 endpoint grid with the paper's SDXL-Turbo JAQ metric."""

import argparse
import itertools
import json
import statistics
import tempfile
import time
from pathlib import Path

import torch
from backend import environment
from huggingface_hub import hf_hub_download
from official_baseline import PROJECT, load_model, load_upstream
from official_jaq import PreferenceJAQ
from protocol import GPUContentionError, digest, write_json
from runtime import guard, selected_device
from yaml import safe_load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grid", type=int, default=50)
    parser.add_argument("--calibration-count", type=int, choices=(20, 25), default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gpu-budget-hours", type=float)
    args = parser.parse_args()
    if args.grid < 2:
        parser.error("--grid must be at least two")
    config = json.loads(Path("config.json").read_text())
    args.output.mkdir(parents=True, exist_ok=args.resume)
    captions_file = Path(
        hf_hub_download(
            "mit-han-lab/svdquant-datasets",
            "sDCI.yaml",
            repo_type="dataset",
            revision=config["calibration_revision"],
            local_files_only=True,
        )
    )
    captions = list(safe_load(captions_file.read_text()).values())[: args.calibration_count]
    prompt_manifest = {"prompts": captions, "source_sha256": digest(captions_file)}
    state = {
        "status": "running",
        "gpu_uuid": selected_device(),
        "environment": environment(),
        "config": config,
        "grid": args.grid,
        "calibration_count": args.calibration_count,
        "objective": "mean(AQ-MAP + 2*HPSv2.1)",
        "quantization": "official quantize_pipe(w4a8)",
        "source_sha256": {
            path.name: digest(path) for path in (Path(__file__), Path("official_baseline.py"), Path("official_jaq.py"))
        },
    }
    metadata_path = args.output / "metadata.json"
    log_path = args.output / "grid.jsonl"
    old_entries, prior_seconds = [], 0.0
    if args.resume:
        prev = json.loads(metadata_path.read_text())
        if prev["status"] == "complete":
            raise ValueError("This grid already completed")
        for field in ("gpu_uuid", "config", "grid", "calibration_count", "source_sha256"):
            if prev[field] != state[field]:
                raise ValueError(f"Resume differs at {field}")
        for field in ("versions", "git_sha", "compiler", "thread_env"):
            if prev["environment"][field] != state["environment"][field]:
                raise ValueError(f"Resume environment differs at {field}")
        if json.loads((args.output / "calibration_prompts.json").read_text()) != prompt_manifest:
            raise ValueError("Resume calibration prompts differ")
        if log_path.exists():
            old_entries = [json.loads(line) for line in log_path.read_text().splitlines()]
        prior_seconds = prev["gpu_session_seconds"]
    budget_hours = args.gpu_budget_hours or config["gpu_budget_hours"]
    state["gpu_budget_hours"] = budget_hours
    state["prior_gpu_session_seconds"] = prior_seconds
    write_json(args.output / "calibration_prompts.json", prompt_manifest)
    write_json(args.output / "metadata.json", state)
    start = time.monotonic()
    try:
        torch.set_grad_enabled(False)
        torch.backends.cudnn.deterministic = True
        quantize, scheduler = load_upstream()
        pipe = load_model(config, "cuda", "w4a8", quantize, scheduler)
        guard()
        scorer = PreferenceJAQ(PROJECT, "cuda")
        state["aq_checkpoint_sha256"] = digest(scorer.aq_checkpoint)
        state["hps_checkpoint_sha256"] = digest(scorer.hps_checkpoint)
        if old_entries and any(prev[key] != state[key] for key in ("aq_checkpoint_sha256", "hps_checkpoint_sha256")):
            raise ValueError("Resume metric checkpoints differ")
        best = max(old_entries, key=lambda row: row["jaq"], default=None)
        points = torch.linspace(0.8, 1.2, args.grid)
        with tempfile.TemporaryDirectory() as tmp, log_path.open("a") as log:
            img_path = Path(tmp) / "aqmap.jpg"
            for i, (x0, e0) in enumerate(itertools.product(points, repeat=2)):
                if (prior_seconds + time.monotonic() - start) / 3600 >= budget_hours:
                    raise TimeoutError("GPU time budget reached")
                pipe.scheduler.sample_coeff = torch.linspace(x0, 1, 4)
                pipe.scheduler.model_coeff = torch.linspace(e0, 1, 4)
                if i < len(old_entries):
                    row = old_entries[i]
                    if (
                        row["trial"] != i
                        or row["sample"] != pipe.scheduler.sample_coeff.tolist()
                        or row["model"] != pipe.scheduler.model_coeff.tolist()
                        or len(row["scores"]) != len(captions)
                    ):
                        raise ValueError(f"Saved grid trial {i} differs")
                    continue
                call_start = time.monotonic()
                scores = []
                for j in range(0, len(captions), 5):
                    guard()
                    torch.manual_seed(42)
                    batch = captions[j : j + 5]
                    pictures = pipe(prompt=batch, num_inference_steps=4, guidance_scale=0.0).images
                    for image, prompt in zip(pictures, batch):
                        scores.append(scorer.score(image, prompt, img_path))
                    guard()
                row = {
                    "trial": i,
                    "sample": pipe.scheduler.sample_coeff.tolist(),
                    "model": pipe.scheduler.model_coeff.tolist(),
                    "timesteps": None,
                    "jaq": statistics.mean(s["jaq"] for s in scores),
                    "scores": scores,
                    "wall_s": time.monotonic() - call_start,
                }
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                if best is None or row["jaq"] > best["jaq"]:
                    best = row
                    write_json(args.output / "best_so_far.json", best)
                print(f"trial {i + 1}/{args.grid**2} JAQ={row['jaq']:.5f}, elapsed={row['wall_s']:.2f}s", flush=True)
                if i == 0:
                    write_json(
                        args.output / "budget_estimate.json",
                        {
                            "first_trial_wall_s": row["wall_s"],
                            "projected_grid_hours_at_first_trial_rate": row["wall_s"] * args.grid**2 / 3600,
                        },
                    )
        write_json(args.output / "best.json", best)
        state["status"] = "complete"
    except KeyboardInterrupt:
        state["status"] = "cancelled"
        raise
    except Exception as error:
        state["status"] = "failed"
        state["error"] = str(error)
        raise
    finally:
        state["gpu_session_seconds"] = prior_seconds + time.monotonic() - start
        write_json(args.output / "metadata.json", state)


if __name__ == "__main__":
    try:
        main()
    except GPUContentionError:
        raise SystemExit(75)
