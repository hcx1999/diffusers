import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from calibration import calibrate, tree_to
from dirotq_plugin import load_transformer, save_transformer
from PIL import Image
from prepare_model import MODEL_ID, MODEL_REVISION
from reference import convert_reference, load_reference


EVALUATION = [
    {
        "id": "smoke_city",
        "prompt": "A red bicycle beside a brick wall on a quiet city street, afternoon sunlight.",
        "seed": 9021,
    },
    {
        "id": "smoke_lake",
        "prompt": "A wooden cabin beside a mountain lake, pine trees reflected in calm water.",
        "seed": 9022,
    },
]


def image_metrics(candidate, baseline):
    difference = (candidate.double() - baseline.double()).abs()
    mse = difference.square().mean().item()
    return {
        "mse": mse,
        "psnr_db": None if mse == 0 else -10 * math.log10(mse),
        "max_abs": difference.max().item(),
        "exact": bool(torch.equal(candidate, baseline)),
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def config_for_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: config_for_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [config_for_json(item) for item in value]
    return value


@torch.no_grad()
def main(args):
    from transformers import T5Tokenizer

    from diffusers import PixArtSigmaPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("Pretrained smoke requires an idle CUDA GPU")
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    reference = load_reference(args.reference)
    cfg = yaml.safe_load((args.reference / "models/pixart-sigma/config.yaml").read_text())
    prompts = yaml.safe_load((args.reference / "models/pixart-sigma/calib_prompts.yaml").read_text())
    calibration = [
        {"id": key, "prompt": value, "seed": 7100 + index}
        for index, (key, value) in enumerate(list(prompts.items())[: args.calibration_prompts])
    ]
    if {item["prompt"] for item in calibration} & {item["prompt"] for item in EVALUATION}:
        raise ValueError("Calibration/evaluation prompt overlap")
    provenance = json.loads((args.model / "download_provenance.json").read_text())
    if provenance != {"model_id": MODEL_ID, "revision": MODEL_REVISION}:
        raise ValueError("Model download does not match the pinned checkpoint")
    report = {
        "status": "loading",
        "purpose": "plugin correctness smoke; not a paper-quality reproduction",
        "model": provenance,
        "author_commit": reference.commit,
        "diffusers_commit": args.diffusers_revision,
        "experiment_source_sha256": {
            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ["smoke.py", "calibration.py", "reference.py", "dirotq_plugin/runtime.py"]
        },
        "gpu": torch.cuda.get_device_name(),
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in ["torch", "transformers", "safetensors"]},
        "calibration_prompts": calibration,
        "evaluation_prompts": EVALUATION,
        "evaluation_source": "two hand-written engineering smoke prompts, not MJHQ or sDCI",
        "steps": 20,
        "guidance_scale": 4.5,
        "clean_caption": False,
        "generator_device": "cpu",
        "batch_size": 1,
        "height": 1024,
        "width": 1024,
        "weight_method": "gptq",
        "weight_bits": 4,
        "weight_group_size": 64,
        "down_projection_activations": 16,
        "packed_low_bit": False,
        "basis_collection": "author moments/eigh, unused down-projection basis replaced by identity",
        "hessian_collection": "all teacher trajectory states, both CFG branches, 2 * XTX / token_count",
        "quality_claim_limit": "PSNR measures paired similarity only; no FID or quality-preservation claim",
        "timing_claim_limit": "no speed claim; trace hooks transfer tensors to CPU",
        "metrics": {},
        "phase_seconds": {},
    }
    write_json(args.output / "report.json", report)
    tokenizer = T5Tokenizer.from_pretrained(args.model / "tokenizer", local_files_only=True)
    pipe = PixArtSigmaPipeline.from_pretrained(
        args.model, tokenizer=tokenizer, torch_dtype=torch.float16, local_files_only=True
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.transformer.eval().requires_grad_(False)
    report["scheduler"] = config_for_json(dict(pipe.scheduler.config))
    report["status"] = "collecting_teacher_inputs"
    write_json(args.output / "report.json", report)

    def generate(item):
        return pipe(
            item["prompt"],
            generator=torch.Generator("cpu").manual_seed(item["seed"]),
            num_inference_steps=20,
            guidance_scale=4.5,
            height=1024,
            width=1024,
            clean_caption=False,
            output_type="pt",
        ).images.cpu()

    cache = []
    handle = pipe.transformer.register_forward_pre_hook(
        lambda model, inputs, kwargs: cache.append((tree_to(inputs, "cpu"), tree_to(kwargs, "cpu"))), with_kwargs=True
    )
    started = time.perf_counter()
    try:
        for item in calibration:
            generate(item)
    finally:
        handle.remove()
    report["teacher_forward_count"] = len(cache)
    report["phase_seconds"]["teacher_cache"] = time.perf_counter() - started
    if len(cache) != 20 * len(calibration):
        raise RuntimeError("Unexpected number of teacher trajectory steps")
    report["status"] = "fp16_evaluation"
    write_json(args.output / "report.json", report)

    outputs, traces = {}, {}

    def evaluate(label):
        report["status"] = f"evaluating_{label}"
        write_json(args.output / "report.json", report)
        outputs[label], traces[label] = [], []
        for item in EVALUATION:
            trace = []

            def capture(model, inputs, output):
                value = output[0] if isinstance(output, tuple) else output.sample
                if not torch.isfinite(value).all():
                    raise RuntimeError(f"Nonfinite transformer output: {label}")
                trace.append(value.detach().cpu().clone())

            handle = pipe.transformer.register_forward_hook(capture)
            try:
                image = generate(item)
            finally:
                handle.remove()
            if not torch.isfinite(image).all():
                raise RuntimeError(f"Nonfinite generated image: {label}")
            if len(trace) != report["steps"]:
                raise RuntimeError(f"Incomplete denoising trace: {label}")
            outputs[label].append(image)
            traces[label].append(trace)
            pixels = (image[0].permute(1, 2, 0).float().numpy() * 255).round().clip(0, 255).astype(np.uint8)
            Image.fromarray(pixels).save(args.output / f"{item['id']}_{label}.png")
        if label != "fp16":
            report["metrics"][label] = [image_metrics(x, y) for x, y in zip(outputs[label], outputs["fp16"])]
            report.setdefault("denoising_mse_vs_fp16", {})[label] = [
                [(x.double() - y.double()).square().mean().item() for x, y in zip(xs, ys)]
                for xs, ys in zip(traces[label], traces["fp16"])
            ]
        write_json(args.output / "report.json", report)

    evaluate("fp16")
    report["status"] = "calibrating"
    write_json(args.output / "report.json", report)
    print("Starting PCA and GPTQ calibration", flush=True)
    started = time.perf_counter()
    calibrate(pipe.transformer, cache, cfg, reference)
    torch.cuda.synchronize()
    report["phase_seconds"]["pca_gptq"] = time.perf_counter() - started
    evaluate("author")
    convert_reference(pipe.transformer, reference)
    evaluate("plugin")
    report["author_plugin"] = [image_metrics(x, y) for x, y in zip(outputs["plugin"], outputs["author"])]
    report["author_plugin_step_max_abs"] = [
        [(x.float() - y.float()).abs().max().item() for x, y in zip(xs, ys)]
        for xs, ys in zip(traces["plugin"], traces["author"])
    ]
    if any(value != 0 for series in report["author_plugin_step_max_abs"] for value in series):
        write_json(args.output / "report.json", report)
        raise RuntimeError("Author/plugin denoising outputs differ; inspect before extending the experiment")
    report["status"] = "saving_checkpoint"
    write_json(args.output / "report.json", report)
    save_transformer(pipe.transformer, args.output / "transformer", report)
    pipe.transformer = load_transformer(args.output / "transformer", device="cuda")
    evaluate("reloaded")
    report["plugin_reloaded"] = [image_metrics(x, y) for x, y in zip(outputs["plugin"], outputs["reloaded"])]
    report["plugin_reloaded_step_max_abs"] = [
        [(x.float() - y.float()).abs().max().item() for x, y in zip(xs, ys)]
        for xs, ys in zip(traces["plugin"], traces["reloaded"])
    ]
    if any(value != 0 for series in report["plugin_reloaded_step_max_abs"] for value in series):
        write_json(args.output / "report.json", report)
        raise RuntimeError("Denoising outputs changed after checkpoint reload")
    if not all(item["exact"] for item in report["plugin_reloaded"] + report["author_plugin"]):
        write_json(args.output / "report.json", report)
        raise RuntimeError("Generated images changed after conversion or checkpoint reload")
    report["denoising_mse_vs_fp16"] = {
        label: [
            [(x.double() - y.double()).square().mean().item() for x, y in zip(xs, ys)]
            for xs, ys in zip(traces[label], traces["fp16"])
        ]
        for label in ["author", "plugin", "reloaded"]
    }
    report["status"] = "complete"
    write_json(args.output / "report.json", report)
    print(json.dumps({"status": report["status"], "metrics": report["metrics"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path(__file__).parent / "work/DiRotQ")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diffusers-revision", required=True)
    parser.add_argument("--calibration-prompts", type=int, default=4, choices=range(1, 129))
    args = parser.parse_args()
    output_existed = args.output.exists()
    try:
        main(args)
    except Exception as error:
        report_path = args.output / "report.json"
        if not output_existed and report_path.exists():
            report = json.loads(report_path.read_text())
            report["failed_stage"] = report["status"]
            report["status"] = "failed"
            report["error"] = {"type": type(error).__name__, "message": str(error)}
            write_json(report_path, report)
        raise
