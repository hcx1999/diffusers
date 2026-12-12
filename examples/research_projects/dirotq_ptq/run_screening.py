import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from calibration import calibrate, tree_to
from dirotq_plugin import load_transformer, save_transformer
from PIL import Image
from reference import convert_reference, load_reference
from screening_plan import fingerprint
from smoke import config_for_json, write_json
from transformers import T5Tokenizer


def load_pipeline(model_path, checkpoint=None):
    from diffusers import PixArtSigmaPipeline

    tokenizer = T5Tokenizer.from_pretrained(model_path / "tokenizer", local_files_only=True)
    extra = {"transformer": load_transformer(checkpoint)} if checkpoint else {}
    pipe = PixArtSigmaPipeline.from_pretrained(
        model_path, tokenizer=tokenizer, torch_dtype=torch.float16, local_files_only=True, **extra
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.transformer.eval().requires_grad_(False)
    return pipe


def generate(pipe, item, settings, output_type="pt"):
    return pipe(
        item["prompt"], generator=torch.Generator("cpu").manual_seed(item["seed"]), output_type=output_type, **settings
    ).images


@torch.no_grad()
def main(args):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    plan = json.loads(args.plan.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    source_names = ["run_screening.py", "calibration.py", "gptq_codes.py", "reference.py", "dirotq_plugin/runtime.py"]
    report = {
        "status": "loading",
        "mode": args.mode,
        "plan_sha256": fingerprint(plan),
        "plan": plan,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "source_sha256": {
            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest() for name in source_names
        },
        "runtime": "reference_fake_quant" if args.mode != "fp16" else "fp16",
        "packed_execution": False,
        "progress": 0,
    }
    write_json(args.output / "run.json", report)
    checkpoint = args.checkpoint if args.mode == "dirotq" else None
    if args.mode == "dirotq" and checkpoint is None:
        raise ValueError("DiRotQ generation requires the calibrated checkpoint")
    pipe = load_pipeline(args.model, checkpoint)
    report["scheduler"] = config_for_json(dict(pipe.scheduler.config))
    if args.mode == "calibrate":
        report["status"] = "collecting_teacher_inputs"
        write_json(args.output / "run.json", report)
        cache = []
        cache_key = fingerprint(
            {
                "model": plan["model_revision"],
                "settings": plan["settings"],
                "calibration": plan["calibration"],
                "dtype": "float16",
                "tf32": False,
            }
        )
        started = time.perf_counter()
        if args.teacher_cache and args.teacher_cache.exists():
            saved = torch.load(args.teacher_cache, map_location="cpu", weights_only=True)
            if saved["fingerprint"] != cache_key:
                raise ValueError("Teacher cache does not match this calibration plan")
            cache = saved["states"]
        else:
            handle = pipe.transformer.register_forward_pre_hook(
                lambda model, inputs, kwargs: cache.append((tree_to(inputs, "cpu"), tree_to(kwargs, "cpu"))),
                with_kwargs=True,
            )
            try:
                for index, item in enumerate(plan["calibration"], start=1):
                    generate(pipe, item, plan["settings"], output_type="latent")
                    report["progress"] = index
                    if index % 8 == 0:
                        print(f"Teacher prompts: {index}/{len(plan['calibration'])}", flush=True)
                        write_json(args.output / "run.json", report)
            finally:
                handle.remove()
            if args.teacher_cache:
                args.teacher_cache.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"fingerprint": cache_key, "states": cache}, args.teacher_cache)
        if len(cache) != len(plan["calibration"]) * plan["settings"]["num_inference_steps"]:
            raise RuntimeError("Incomplete teacher trajectory cache")
        report.update(
            teacher_forward_count=len(cache),
            teacher_seconds=time.perf_counter() - started,
            status="calibrating",
            progress=0,
        )
        write_json(args.output / "run.json", report)
        reference = load_reference(args.reference)
        cfg = yaml.safe_load((args.reference / "models/pixart-sigma/config.yaml").read_text())
        started = time.perf_counter()
        calibrate(pipe.transformer, cache, cfg, reference, packed_output=args.output / "integer_codes")
        torch.cuda.synchronize()
        report["calibration_seconds"] = time.perf_counter() - started
        probes = [cache[0], cache[-1]]
        expected = [pipe.transformer(*tree_to(a, "cuda"), **tree_to(k, "cuda"))[0].cpu() for a, k in probes]
        convert_reference(pipe.transformer, reference)
        for (a, k), target in zip(probes, expected):
            torch.testing.assert_close(
                pipe.transformer(*tree_to(a, "cuda"), **tree_to(k, "cuda"))[0].cpu(), target, atol=0, rtol=0
            )
        report["status"] = "saving_checkpoint"
        write_json(args.output / "run.json", report)
        save_transformer(pipe.transformer, args.output / "transformer", report)
        pipe.transformer = load_transformer(args.output / "transformer", "cuda")
        for (a, k), target in zip(probes, expected):
            torch.testing.assert_close(
                pipe.transformer(*tree_to(a, "cuda"), **tree_to(k, "cuda"))[0].cpu(), target, atol=0, rtol=0
            )
        report["checkpoint_probe_exact"] = True
    else:
        report["status"] = "generating"
        if checkpoint:
            report["checkpoint"] = str(checkpoint)
            report["checkpoint_manifest_sha256"] = hashlib.sha256(
                (checkpoint / "dirotq.json").read_bytes()
            ).hexdigest()
        write_json(args.output / "run.json", report)
        images = args.output / "images"
        images.mkdir()
        started = time.perf_counter()
        for index, item in enumerate(plan["evaluation"], start=1):
            tensor = generate(pipe, item, plan["settings"])[0].detach().cpu()
            if not torch.isfinite(tensor).all():
                raise RuntimeError(f"Nonfinite image for {item['id']}")
            pixels = (tensor.permute(1, 2, 0).float().numpy() * 255).round().clip(0, 255).astype(np.uint8)
            Image.fromarray(pixels).save(images / f"{item['id']}.png")
            report["progress"] = index
            if index % 10 == 0 or index == len(plan["evaluation"]):
                report["generation_wall_seconds_including_io"] = time.perf_counter() - started
                write_json(args.output / "run.json", report)
                print(f"Generated {args.mode}: {index}/{len(plan['evaluation'])}", flush=True)
    report["status"] = "complete"
    write_json(args.output / "run.json", report)
    print(f"Completed {args.mode}: {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["calibrate", "fp16", "dirotq"], required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--teacher-cache", type=Path)
    parser.add_argument("--reference", type=Path, default=Path(__file__).parent / "work/DiRotQ")
    args = parser.parse_args()
    existed = args.output.exists()
    try:
        main(args)
    except Exception as error:
        report_path = args.output / "run.json"
        if not existed and report_path.exists():
            report = json.loads(report_path.read_text())
            report.update(
                failed_stage=report["status"],
                status="failed",
                error={"type": type(error).__name__, "message": str(error)},
            )
            write_json(report_path, report)
        raise
