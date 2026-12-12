"""Paired PixArt pipeline timings with FP16 attention and optional packed FFN up projections."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from benchmark_epilogue import Projection
from benchmark_native import error_metrics
from dirotq_plugin import load_transformer
from gptq_codes import unpack_int4
from native_int4 import PackedW4A4Probe, load_packer
from PIL import Image
from run_screening import generate, load_pipeline
from safetensors import safe_open
from score_screening import bootstrap
from screening_plan import fingerprint
from transformers import CLIPModel, CLIPProcessor


class HybridUp(torch.nn.Module):
    def __init__(self, adapter, packer):
        super().__init__()
        self.projection = Projection([adapter], packer)

    def forward(self, x):
        out = self.projection.forward(x, "epilogue")
        return out.reshape(*x.shape[:-1], out.size(-1))


def prepare_layers(calibration, transformer, reference):
    quantized = load_transformer(calibration / "transformer", "cuda").eval()
    packer = load_packer(reference)
    specs = json.loads((calibration / "integer_codes/codes.json").read_text())["layers"]
    replacements = []
    with safe_open(str(calibration / "integer_codes/codes.safetensors"), framework="pt", device="cuda") as codes:
        for index, block in enumerate(transformer.transformer_blocks):
            name = f"transformer_blocks.{index}.ff.net.0.proj"
            spec = specs[name]
            adapter = PackedW4A4Probe(
                quantized.get_submodule(name),
                unpack_int4(codes.get_tensor(name + ".codes"), spec["shape"][1]),
                codes.get_tensor(name + ".scales"),
                spec,
                packer,
                fused_activation=True,
            ).eval()
            module = block.ff.net[0]
            replacements.append((module, module.proj, HybridUp(adapter, packer).eval()))
    return replacements


def clip_pairs(model_path, pairs, records):
    clip = CLIPModel.from_pretrained(model_path, local_files_only=True).eval().to("cuda")
    processor = CLIPProcessor.from_pretrained(model_path, local_files_only=True)
    for pair, record in zip(pairs, records):
        images = [Image.fromarray(pair[mode]) for mode in ("fp16", "hybrid")]
        batch = processor(
            text=[record["prompt"]] * 2, images=images, return_tensors="pt", padding=True, truncation=True
        )
        outputs = clip(**batch.to("cuda"))
        scores = (100 * (outputs.image_embeds * outputs.text_embeds).sum(-1).clamp(min=0)).cpu().tolist()
        record.update(clip_fp16=scores[0], clip_hybrid=scores[1], clip_delta=scores[1] - scores[0])


@torch.no_grad()
def main(args):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    plan = json.loads((args.calibration.parent / "plan.json").read_text())
    metadata = json.loads((args.calibration / "run.json").read_text())
    if metadata["status"] != "complete" or metadata["plan_sha256"] != fingerprint(plan):
        raise ValueError("Calibration plan mismatch")
    pipe = load_pipeline(args.model)
    pipe.transformer.fuse_qkv_projections()
    layers = prepare_layers(args.calibration, pipe.transformer, args.reference)
    rng = np.random.default_rng(42)
    categories = sorted({row["category"] for row in plan["evaluation"]})
    prompts = []
    for category in categories:
        subset = [row for row in plan["evaluation"] if row["category"] == category]
        prompts.extend(subset[:2])
    rng.shuffle(prompts)
    files = [
        "benchmark_hybrid.py",
        "benchmark_epilogue.py",
        "native_int4.py",
        "fused_activation.py",
        "run_screening.py",
    ]
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "plan_sha256": fingerprint(plan),
        "settings": plan["settings"],
        "fused_qkv_both": True,
        "ff_up_count": len(layers),
        "timing": "synchronized wall time from prompt to decoded GPU tensor, excluding CPU copy, CLIP and I/O",
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files
        },
        "status": "running",
        "records": [],
    }

    def switch(mode):
        for module, original, hybrid in layers:
            module.proj = original if mode == "fp16" else hybrid

    errors = []

    def check(module, values, output):
        if len(errors) < len(layers):
            reference = module.projection.first(values[0])
            metrics = error_metrics(output, reference)
            if not torch.isfinite(output).all() or metrics["relative_rmse"] >= 0.002:
                raise ValueError(f"Unexpected fused result: {metrics}")
            errors.append(metrics)

    switch("hybrid")
    handles = [hybrid.register_forward_hook(check) for _, _, hybrid in layers]
    generate(pipe, plan["evaluation"][2], plan["settings"])
    for handle in handles:
        handle.remove()
    if len(errors) != len(layers):
        raise RuntimeError("Incomplete FFN check")
    report["first_step_vs_native"] = errors
    for mode in ("fp16", "hybrid", "fp16"):
        switch(mode)
        generate(pipe, plan["evaluation"][2], plan["settings"])
    print("Warmup complete", len(errors), flush=True)
    pairs = []
    orders = [("fp16", "hybrid"), ("hybrid", "fp16")] * len(categories)
    rng.shuffle(orders)
    for item, order in zip(prompts, orders):
        record = {**item, "order": order}
        pair = {}
        for mode in order:
            switch(mode)
            torch.cuda.synchronize()
            start = time.perf_counter()
            output = generate(pipe, item, plan["settings"])
            torch.cuda.synchronize()
            record[mode + "_s"] = time.perf_counter() - start
            if not torch.isfinite(output).all():
                raise ValueError("Nonfinite pixels")
            pair[mode] = (output[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
        pairs.append(pair)
        record["saving_ms"] = 1000 * (record["fp16_s"] - record["hybrid_s"])
        report["records"].append(record)
        if len(pairs) % 5 == 0:
            print("Pairs", len(pairs), flush=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    clip_pairs(args.model.parent / "metric_models/clip", pairs, report["records"])
    records = report["records"]
    report["summary"] = {
        key: bootstrap([record[key] for record in records], [record["category"] for record in records])
        for key in ("fp16_s", "hybrid_s", "saving_ms", "clip_fp16", "clip_hybrid", "clip_delta")
    }
    report["status"] = "complete"
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["calibration", "model", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path(__file__).parent / "work/DiRotQ")
    main(parser.parse_args())
