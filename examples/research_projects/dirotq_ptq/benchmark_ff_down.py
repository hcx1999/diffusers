"""Benchmark the PixArt FFN with fused GELU and unsigned INT4 inputs to the down projection."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from benchmark_epilogue import measure
from benchmark_native import error_metrics
from benchmark_rotation import arguments, structured
from benchmark_rotation_pipeline import DirectUp, evaluate_clip
from gptq_codes import unpack_int4
from native_int4 import load_packer
from nunchaku.ops.gemm import svdq_gemm_w4a4_cuda
from reference import load_reference
from run_screening import generate, load_pipeline
from safetensors import safe_open
from score_screening import bootstrap
from screening_plan import fingerprint
from torch.nn import functional as F
from triton.language.extra.cuda import libdevice


# Nunchaku's INT4 GELU epilogue shifts its output before unsigned quantization.
SHIFT = 0.171875


@triton.jit
def _pack_gelu_output(X, PACKED, SCALES, SHIFT_VALUE: tl.constexpr):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    group = tl.program_id(1)
    col = tl.arange(0, 64)
    values = tl.load(X + row[:, None] * 4608 + group * 64 + col[None, :])
    values = (values + SHIFT_VALUE).to(tl.float16).to(tl.float32)
    scale = tl.max(tl.abs(values), axis=1) * (1.0 / 15.0)
    rounded = libdevice.nearbyint(values / tl.maximum(scale[:, None], 1.0e-8))
    codes = tl.minimum(tl.maximum(rounded, 0.0), 15.0).to(tl.uint32)
    words = tl.arange(0, 8)
    data = tl.sum(codes.reshape(32, 8, 8) << (words[None, None, :] * 4), axis=2)
    tile = (row // 256 * 72 + group) * 16 + row % 256 // 16
    lane = (row % 8)[:, None] * 4 + words[None, :] % 4
    register = words[None, :] // 4 * 2 + (row % 16 // 8)[:, None]
    tl.store(PACKED + (tile[:, None] * 32 + lane) * 4 + register, data)
    tl.store(SCALES + tile * 16 + row % 8 * 2 + row % 16 // 8, scale)


def unpack_activation(packed, scales):
    rows = packed.size(0)
    groups = 72
    words = packed.view(torch.int32).reshape(rows // 256, groups, 8, 2, 8, 4, 2, 2)
    words = words.permute(0, 2, 3, 7, 4, 1, 6, 5).contiguous()
    shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    codes = ((words[..., None] >> shifts) & 15).reshape(rows, groups, 64)
    factors = scales.reshape(rows // 256, groups, 8, 2, 8, 2).permute(0, 2, 3, 5, 4, 1)
    return codes.float() * factors.reshape(rows, groups, 1).float() - SHIFT


class PackedFFN(torch.nn.Module):
    def __init__(self, up, down, codes, scales, packer):
        super().__init__()
        if codes.shape != (1152, 4608) or scales.shape != (1152, 72):
            raise ValueError("Expected 72 groups of 64 PixArt FFN channels")
        self.up = up
        self.register_buffer("weight", packer.pack_weight(codes.int()))
        self.register_buffer("scales", packer.pack_scale(scales.half(), group_size=64))
        # Subtract exactly the shift applied by the up kernel, using the deployed weights.
        sums = codes.reshape(1152, 72, 64).sum(-1).float()
        bias = down.bias.float() if down.bias is not None else sums.new_zeros(1152)
        corrected = bias - SHIFT * (sums * scales.half().float()).sum(1)
        self.register_buffer("bias", packer.pack_scale(corrected.half()[:, None], group_size=-1))
        self.register_buffer("smooth", scales.new_ones(4608, dtype=torch.float16))

    def intermediate(self, x, fused):
        rows = x.numel() // 1152
        if x.shape[-1] != 1152 or not x.is_contiguous() or rows % 256 or x.dtype != torch.float16:
            raise ValueError("Expected 256-row aligned contiguous PixArt FP16 inputs")
        out = torch.empty((rows, 2304), device=x.device, dtype=torch.uint8)
        factors = x.new_empty(72, rows)
        if fused:
            p = self.up.projection
            activation, scales, residual = self.up.pack(x)
            svdq_gemm_w4a4_cuda(
                activation,
                p.weight,
                qout=out,
                ascales=scales,
                wscales=p.scales,
                oscales=factors,
                lora_act_in=residual,
                lora_up=p.up,
                lora_scales=p.factors,
                bias=p.packed_bias,
                smooth_factor=self.smooth,
            )
        else:
            y = F.gelu(self.up(x), approximate="tanh")
            _pack_gelu_output[(rows // 32, 72)](y, out.view(torch.int32), factors, SHIFT, num_warps=4)
        return out, factors

    def forward(self, x, fused=True):
        packed, scales = self.intermediate(x, fused)
        output = x.new_empty(packed.shape[0], 1152)
        svdq_gemm_w4a4_cuda(
            packed,
            self.weight,
            out=output,
            ascales=scales,
            wscales=self.scales,
            bias=self.bias,
            act_unsigned=True,
            lora_scales=[],
        )
        return output.view_as(x)


def check(ffn, x, original, codes, scales):
    packed, factors = ffn.intermediate(x, True)
    restored = unpack_activation(packed, factors).flatten(1)
    weight = codes.float() * scales.half().float().repeat_interleave(64, dim=1)
    expected = F.linear(restored, weight, None if original.bias is None else original.bias.float())
    out = ffn(x)
    native = error_metrics(out.reshape_as(expected), expected)
    separate = error_metrics(out, ffn(x, False))
    y = F.gelu(ffn.up(x), approximate="tanh")
    reference = original(y)
    quant = error_metrics(out, reference)
    if not torch.isfinite(out).all() or not torch.isfinite(expected).all():
        raise ValueError("Nonfinite FFN reference or output")
    if native["relative_rmse"] > 0.01 or separate["relative_rmse"] > 0.04:
        raise ValueError(f"Unexpected packing or kernel error: {native}, {separate}")
    return {"vs_unpacked": native, "vs_separate": separate, "vs_fp16_down": quant}


class UpOnly(torch.nn.Module):
    def __init__(self, up, down):
        super().__init__()
        self.up = up
        self.down = down

    def forward(self, x):
        return self.down(F.gelu(self.up(x), approximate="tanh"))


def make_ffn(index, original, cache, source, reference, packer, x):
    if len(original.net) != 3 or original.net[0].approximate != "tanh" or original.training:
        raise ValueError("Expected inference-mode PixArt FFN with tanh GELU")
    prefix = f"transformer_blocks.{index}.ff.net."
    h = cache["hessians"][prefix + "0.proj"].cuda()
    probe = structured([original.net[0].proj], h, reference, packer, True)[0]
    up = DirectUp(probe, packer).eval()
    down = original.net[2]
    codes = unpack_int4(source.get_tensor(prefix + "2.codes"), 4608)
    scales = source.get_tensor(prefix + "2.scales")
    fused = PackedFFN(up, down, codes, scales, packer).eval()
    metrics = check(fused, x, down, codes, scales)
    return {"fp16": original, "up": UpOnly(up, down).eval(), "both": fused}, metrics


def summarize(records, modes):
    categories = [row["category"] for row in records]
    result = {}
    for mode in modes:
        times = np.array([r[mode]["seconds"] for r in records])
        scores = np.array([r[mode]["clip"] for r in records])
        stats = {"seconds": float(times.mean()), "clip": float(scores.mean())}
        for base in ["fp16", "up"]:
            diffs = np.array([r[base]["seconds"] for r in records]) - times
            stats["saving_ms_vs_" + base] = bootstrap(diffs * 1000, categories)
            stats["clip_delta_vs_" + base] = bootstrap(
                scores - np.array([r[base]["clip"] for r in records]), categories
            )
        result[mode] = stats
    return result


@torch.no_grad()
def main(args):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    plan = json.loads((args.calibration.parent / "plan.json").read_text())
    cache = torch.load(
        args.teacher_cache.parent / "rotation_hessians_128_v1.pt", map_location="cpu", weights_only=True
    )
    calibration = json.loads((args.calibration / "run.json").read_text())
    if (
        cache["plan"] != fingerprint(plan)
        or calibration["plan_sha256"] != cache["plan"]
        or not calibration["checkpoint_probe_exact"]
    ):
        raise ValueError("Checkpoint and calibration plan mismatch")
    reference = load_reference(args.reference)
    packer = load_packer(args.reference)
    pipe = load_pipeline(args.model)
    pipe.transformer.fuse_qkv_projections()
    blocks = pipe.transformer.transformer_blocks
    modes = ["fp16", "up", "both"]
    files = [
        "benchmark_ff_down.py",
        "benchmark_rotation.py",
        "benchmark_rotation_pipeline.py",
        "benchmark_epilogue.py",
        "native_int4.py",
        "fused_activation.py",
        "run_screening.py",
        "score_screening.py",
    ]
    report = {
        "status": "running",
        "plan_sha256": cache["plan"],
        "settings": plan["settings"],
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "up_indices": cache["indices"],
        "author": reference.commit,
        "modes": modes,
        "checks": [],
        "ff_timing": {},
        "source_sha256": {f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in files},
        "records": [],
    }

    def save():
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    warmup = plan["evaluation"][3]
    samples = {}

    def capture(i, x):
        if i not in samples:
            samples[i] = x.detach().contiguous().clone()

    hooks = [
        b.ff.register_forward_pre_hook(lambda module, values, i=i: capture(i, values[0])) for i, b in enumerate(blocks)
    ]
    generate(pipe, warmup, plan["settings"])
    for hook in hooks:
        hook.remove()
    if len(samples) != len(blocks) or len(blocks) != 28:
        raise ValueError("Missing FFN inputs")
    slots = []
    with safe_open(str(args.calibration / "integer_codes/codes.safetensors"), framework="pt", device="cuda") as source:
        for index, block in enumerate(blocks):
            x = samples[index]
            versions, errors = make_ffn(index, block.ff, cache, source, reference, packer, x)
            slots.append(versions)
            report["checks"].append(errors)
            if index in [0, 14, 27]:
                paths = {name: lambda fn=fn: fn(x) for name, fn in versions.items()}
                paths["separate"] = lambda: versions["both"](x, False)
                timing = measure(paths, loops=5, repeats=40)
                report["ff_timing"][str(index)] = timing
                print("FFN", index, {k: round(v["median_ms"], 5) for k, v in timing.items()}, errors, flush=True)
                save()
    samples.clear()
    if sum(t["both"]["median_ms"] for t in report["ff_timing"].values()) >= sum(
        t["up"]["median_ms"] for t in report["ff_timing"].values()
    ):
        report["status"] = "no_incremental_speedup"
        save()
        return

    def switch(mode):
        for block, versions in zip(blocks, slots):
            block.ff = versions[mode]

    for mode in modes:
        switch(mode)
        generate(pipe, warmup, plan["settings"])
    rng = np.random.default_rng(42)
    items = []
    for category in sorted({r["category"] for r in plan["evaluation"]}):
        items.extend([r for r in plan["evaluation"] if r["category"] == category][:3])
    rng.shuffle(items)
    orders = []
    for _ in range(len(items) // 3):
        base = modes.copy()
        rng.shuffle(base)
        orders.extend([base[i:] + base[:i] for i in range(3)])
    rng.shuffle(orders)
    images = []
    for item, order in zip(items, orders, strict=True):
        group = {}
        record = {**item, "order": order}
        for mode in order:
            switch(mode)
            torch.cuda.synchronize()
            start = time.perf_counter()
            tensor = generate(pipe, item, plan["settings"])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not torch.isfinite(tensor).all():
                raise ValueError("Nonfinite image")
            pixels = (tensor[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
            group[mode] = pixels
            record[mode] = {"seconds": elapsed, "rgb_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}
        images.append(group)
        report["records"].append(record)
        if len(images) % 5 == 0:
            save()
            print("Pairs", len(images), flush=True)
    evaluate_clip(report["records"], images, modes, args.model.parent / "metric_models/clip")
    report["summary"] = summarize(report["records"], modes)
    report["status"] = "complete"
    save()
    print(report["summary"], flush=True)


if __name__ == "__main__":
    main(arguments())
