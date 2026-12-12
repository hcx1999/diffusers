"""Evaluate structured FFN rotation and one-pass packing against fused FP16 and dense DiRotQ."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from benchmark_epilogue import Projection, measure, pack_residual
from benchmark_hybrid import HybridUp, prepare_layers
from benchmark_rotation import arguments, structured
from fused_activation import _half
from native_int4 import load_packer
from nunchaku.ops.gemm import svdq_gemm_w4a4_cuda
from PIL import Image
from reference import load_reference
from run_screening import generate, load_pipeline
from score_screening import bootstrap
from screening_plan import fingerprint
from transformers import CLIPModel, CLIPProcessor
from triton.language.extra.cuda import libdevice


@triton.jit
def _residual_offset(row, col):
    # Rank 208 consists of 192 FP16 features, 15 zero-point corrections and a zero.
    tile = (row // 256) * 13 + col // 16
    reg = (col % 16 // 8) * 4 + (row % 16 // 8) * 2 + col % 2
    lane = row % 8 * 4 + col % 8 // 2
    return ((tile * 16 + row % 256 // 16) * 8 + reg) * 32 + lane


@triton.jit
def _direct_pack(X, ORDER, BLOCK, CODES, SCALES, RESIDUAL, MIX: tl.constexpr):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    group = tl.program_id(1)
    col = tl.arange(0, 64)
    if group >= 16:
        k = (group - 16) * 64 + col
        channels = tl.load(ORDER + 960 + k)
        x = tl.load(X + row[:, None] * 1152 + channels[None, :])
        tl.store(RESIDUAL + _residual_offset(row[:, None], k[None, :]), x.to(tl.float32))
    else:
        channels = tl.load(ORDER + group * 64 + col)
        x = tl.load(X + row[:, None] * 1152 + channels[None, :], group < 15, 0.0)
        if MIX:
            h = tl.load(BLOCK + col[:, None] * 64 + col[None, :])
            x = tl.dot(x, h).to(tl.float16)
        values = x.to(tl.float32)
        lo, hi = tl.min(values, axis=1), tl.max(values, axis=1)
        empty = (lo == 0) & (hi == 0)
        lo, hi = tl.where(empty, -1.0, lo), tl.where(empty, 1.0, hi)
        diff = tl.maximum(_half(hi - lo), tl.full((), 1e-5, tl.float16).to(tl.float32))
        scale = _half(tl.div_rn(diff, 15.0))
        zero = libdevice.nearbyint(_half(tl.div_rn(-lo, scale)))
        rounded = libdevice.nearbyint(_half(tl.div_rn(values, scale[:, None])))
        unsigned = tl.minimum(tl.maximum(_half(rounded + zero[:, None]), 0.0), 15.0)
        codes = tl.where(group < 15, unsigned - 8.0, 0.0).to(tl.int32)
        shifts = tl.arange(0, 8)
        words = tl.sum((codes.reshape(32, 8, 8).to(tl.uint32) & 15) << (shifts[None, None, :] * 4), axis=2)
        warp = (row // 256 * 16 + group) * 8 + row % 256 // 32
        tile = warp * 2 + row % 32 // 16
        half = row % 16 // 8
        lane = row[:, None] % 8 * 4 + shifts[None, :] % 4
        reg = shifts[None, :] // 4 * 2 + half[:, None]
        tl.store(CODES + (tile[:, None] * 32 + lane) * 4 + reg, words)
        tl.store(SCALES + tile * 16 + row % 8 * 2 + half, tl.where(group < 15, scale, 1.0))
        correction = _half(_half(8.0 - zero) * scale)
        tl.store(RESIDUAL + _residual_offset(row, 192 + group), tl.where(group < 15, correction, 0.0))


class DirectUp(torch.nn.Module):
    def __init__(self, probe, packer):
        super().__init__()
        self.projection = Projection([probe], packer)
        if self.projection.rank != 208 or probe.mode not in ("hadamard", "permutation"):
            raise ValueError("Expected a PixArt structured projection")

    def pack(self, x):
        flat = x.view(-1, 1152)
        rows = flat.size(0)
        if flat.dtype != torch.float16 or not flat.is_contiguous() or rows % 256:
            raise ValueError("Expected contiguous PixArt FP16 tiles")
        layer = self.projection.first
        codes = torch.empty((rows, 128), device=x.device, dtype=torch.int32)
        scales = flat.new_empty(16, rows)
        residual = torch.empty((rows, 208), device=x.device, dtype=torch.float32)
        _direct_pack[(rows // 32, 19)](
            flat,
            layer.order,
            layer.block,
            codes,
            scales,
            residual,
            layer.mode == "hadamard",
            enable_fp_fusion=False,
            num_warps=4,
        )
        return codes.view(torch.int8), scales, residual

    def forward(self, x):
        activation, scales, residual = self.pack(x)
        p = self.projection
        out = x.new_empty(activation.size(0), p.outputs)
        svdq_gemm_w4a4_cuda(
            activation,
            p.weight,
            out=out,
            ascales=scales,
            wscales=p.scales,
            lora_act_in=residual,
            lora_up=p.up,
            lora_scales=p.factors,
            bias=p.packed_bias,
        )
        return out.reshape(*x.shape[:-1], p.outputs)

    def check(self, x):
        codes, scales, correction, high, _ = self.projection.first.prepare(x)
        reference = (codes, scales, pack_residual(high, correction, 208))
        for actual, expected in zip(self.pack(x), reference):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        out = self(x)
        torch.testing.assert_close(
            out.reshape(-1, self.projection.outputs), self.projection.forward(x, "epilogue"), atol=0, rtol=0
        )
        if not torch.isfinite(out).all():
            raise ValueError("Nonfinite projection")


def evaluate_clip(rows, images, modes, path):
    model = CLIPModel.from_pretrained(path, local_files_only=True).cuda().eval()
    processor = CLIPProcessor.from_pretrained(path, local_files_only=True)
    for row, group in zip(rows, images):
        batch = processor(
            text=[row["prompt"]] * len(modes),
            images=[Image.fromarray(group[m]) for m in modes],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        out = model(**batch.to("cuda"))
        scores = (100 * (out.image_embeds * out.text_embeds).sum(-1).clamp(min=0)).cpu().tolist()
        for mode, score in zip(modes, scores):
            row[mode]["clip"] = score


def summary(records, modes):
    cats = [r["category"] for r in records]
    result = {}
    for mode in modes:
        times = np.array([r[mode]["seconds"] for r in records])
        scores = np.array([r[mode]["clip"] for r in records])
        stats = {"seconds": float(times.mean()), "clip": float(scores.mean())}
        for base in ("fp16", "dense"):
            baseline = np.array([r[base]["seconds"] for r in records])
            stats["saving_ms_vs_" + base] = bootstrap((baseline - times) * 1000, cats)
            stats["clip_delta_vs_" + base] = bootstrap(scores - np.array([r[base]["clip"] for r in records]), cats)
        result[mode] = stats
    return result


@torch.no_grad()
def main(args):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reference = load_reference(args.reference)
    packer = load_packer(args.reference)
    plan = json.loads((args.calibration.parent / "plan.json").read_text())
    cache = torch.load(
        args.teacher_cache.parent / "rotation_hessians_128_v1.pt", map_location="cpu", weights_only=True
    )
    if cache["plan"] != fingerprint(plan):
        raise ValueError("Unmatched calibration moments")
    pipe = load_pipeline(args.model)
    pipe.transformer.fuse_qkv_projections()
    layers = prepare_layers(args.calibration, pipe.transformer, args.reference)
    modes = ["fp16", "dense", "permutation", "hadamard"]
    slots = []
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "settings": plan["settings"],
        "plan_sha256": fingerprint(plan),
        "calibration_indices": cache["indices"],
        "author": reference.commit,
        "status": "running",
        "records": [],
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in [
                "benchmark_rotation.py",
                "benchmark_rotation_pipeline.py",
                "benchmark_epilogue.py",
                "benchmark_hybrid.py",
                "native_int4.py",
                "fused_activation.py",
            ]
        },
    }
    start = time.perf_counter()
    for index, (module, original, dense) in enumerate(layers):
        versions = {"fp16": original, "dense": dense}
        h = cache["hessians"][f"transformer_blocks.{index}.ff.net.0.proj"].cuda()
        for mode in modes[2:]:
            probe = structured([original], h, reference, packer, mode == "hadamard")[0]
            versions[mode] = DirectUp(probe, packer).eval()
        slots.append((module, versions))
        if len(slots) % 7 == 0:
            print("Prepared", len(slots), flush=True)
    torch.cuda.synchronize()
    report["two_structured_gptq_seconds"] = time.perf_counter() - start
    warmup = plan["evaluation"][2]
    samples = []

    def inspect(module, values):
        if len(samples) < len(slots):
            samples.append(values[0].detach().clone())

    hooks = [versions["fp16"].register_forward_pre_hook(inspect) for _, versions in slots]
    generate(pipe, warmup, plan["settings"])
    for hook in hooks:
        hook.remove()
    if len(samples) != 28:
        raise ValueError("Missing FFN activations")
    for (_, versions), x in zip(slots, samples):
        for mode in modes[2:]:
            versions[mode].check(x)
    report["exact_checks"] = len(slots) * 2
    functions = {mode: lambda mode=mode: slots[0][1][mode](samples[0]) for mode in modes}
    for mode in modes[2:]:
        separate = HybridUp(slots[0][1][mode].projection.first, packer)
        functions[mode + "_separate"] = lambda module=separate: module(samples[0])
    timing = measure(functions)
    report["ff_timing"] = timing
    print("FFN", {k: round(v["median_ms"], 5) for k, v in timing.items()}, flush=True)
    modes = [m for m in modes if m in ("fp16", "dense") or timing[m]["speedup"] > 1]
    del functions
    samples.clear()
    report["modes"] = modes

    def switch(mode):
        for module, versions in slots:
            module.proj = versions[mode]

    for mode in modes:
        switch(mode)
        generate(pipe, warmup, plan["settings"])
    rng = np.random.default_rng(42)
    items = []
    for cat in sorted({item["category"] for item in plan["evaluation"]}):
        items.extend([item for item in plan["evaluation"] if item["category"] == cat][:2])
    rng.shuffle(items)
    orders = []
    for _ in range((len(items) + len(modes) - 1) // len(modes)):
        base = list(modes)
        rng.shuffle(base)
        orders.extend([base[i:] + base[:i] for i in range(len(modes))])
    rng.shuffle(orders)
    images = []
    for item, order in zip(items, orders):
        group = {}
        row = {**item, "order": order}
        for mode in order:
            switch(mode)
            torch.cuda.synchronize()
            start = time.perf_counter()
            output = generate(pipe, item, plan["settings"])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not torch.isfinite(output).all():
                raise RuntimeError("Nonfinite image")
            pixels = (output[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
            group[mode] = pixels
            row[mode] = {"seconds": elapsed, "rgb_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}
        images.append(group)
        report["records"].append(row)
        if len(images) % 5 == 0:
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
            print("Images", len(images), len(modes), flush=True)
    evaluate_clip(report["records"], images, modes, args.model.parent / "metric_models/clip")
    report["summary"] = summary(report["records"], modes)
    report["status"] = "complete"
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for k, v in report["summary"].items():
        print(k, v["seconds"], v["clip"], v["saving_ms_vs_fp16"], flush=True)


if __name__ == "__main__":
    main(arguments())
