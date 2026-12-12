"""Measure PixArt activation packing, branch overlap and output traffic on the same native inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from benchmark_native import benchmark
from calibration import tree_to
from dirotq_plugin import load_transformer
from fused_activation import _quantize_pack, quantize_pack
from gptq_codes import unpack_int4
from native_int4 import PackedW4A4Probe, gemm, load_packer
from safetensors import safe_open
from torch.nn import functional as F


@triton.jit
def _combine(main, correction, tail, out, count, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < count
    a = tl.load(main + index, valid, 0)
    b = tl.load(correction + index, valid, 0)
    c = tl.load(tail + index, valid, 0)
    tl.store(out + index, (a + b).to(tl.float16) + c, valid)


def combine(main, correction, tail):
    out = torch.empty_like(main)
    count = out.numel()
    _combine[(triton.cdiv(count, 1024),)](main, correction, tail, out, count, 1024)
    return out


def pack(low, tile_rows, warps):
    rows, groups, width = low.shape
    padded = triton.cdiv(groups, 2) * 2
    if rows % 256 or width not in (63, 64) or low.dtype != torch.float16:
        raise ValueError("This experiment requires complete 256-row tiles of PixArt FP16 activations")
    packed = torch.empty(rows, padded * 8, dtype=torch.int32, device=low.device)
    scales = low.new_empty(padded, rows)
    correction = low.new_empty(rows, groups)
    _quantize_pack[(rows // tile_rows, padded)](
        low,
        packed,
        scales,
        correction,
        rows,
        groups,
        width,
        *low.stride(),
        padded,
        tile_rows,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return packed.view(torch.int8), scales, correction


def rotate(layer, x):
    flat = x.reshape(-1, layer.in_features)
    rows = flat.size(0)
    if layer.per_head:
        y = torch.einsum("mhd,hde->mhe", flat.reshape(rows, layer.heads, -1), layer.rotation)
        return y[..., : -layer.high], y[..., -layer.high :].reshape(rows, -1)
    y = flat @ layer.rotation
    return y[:, : -layer.high].reshape(rows, layer.groups, layer.group), y[:, -layer.high :]


def interval(baseline, variant):
    base = np.array(baseline["wall_ms"]["samples"])
    test = np.array(variant["wall_ms"]["samples"])
    indices = np.random.default_rng(123).integers(len(base), size=(5000, len(base)))
    savings = 100 * (1 - np.median(test[indices], axis=1) / np.median(base[indices], axis=1))
    return np.quantile(savings, [0.025, 0.975]).tolist()


def measure(layer, x, weight, bias):
    low, high = rotate(layer, x)
    codes, scales, zeros = quantize_pack(low)
    for actual, expected in zip((codes, scales, zeros, high), layer.prepare(x)[:-1]):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    variants = {"original": lambda: quantize_pack(low)}
    for rows, warps in [(8, 2), (16, 2), (32, 4), (32, 8), (64, 4)]:
        name = f"{rows}x{warps}"
        variants[name] = lambda rows=rows, warps=warps: pack(low, rows, warps)
        for actual, expected in zip(variants[name](), (codes, scales, zeros)):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    search = benchmark(variants, warmup=8, repeats=25)
    best = min(search, key=lambda key: search[key]["cuda_ms"]["median"])
    if best == "original":
        selected = quantize_pack
    else:
        tile_rows, warps = map(int, best.split("x"))

        def selected(values):
            return pack(values, tile_rows, warps)

    def project(activation, factors):
        return gemm(activation, layer.qweight, factors, layer.wscales, activation.shape[0], layer.out_features)

    def tail(values):
        return F.linear(values, layer.tail_weight, layer.bias)

    a, b, c = project(codes, scales), zeros @ layer.group_sums, tail(high)
    if not all(t.is_contiguous() and t.shape == a.shape and t.dtype == torch.float16 for t in (a, b, c)):
        raise ValueError("Unexpected output layout")
    stages = benchmark(
        {
            "rotation_and_split": lambda: rotate(layer, x),
            "quantize_pack": lambda: quantize_pack(low),
            "selected_pack": lambda: selected(low),
            "gemm": lambda: project(codes, scales),
            "zero_correction": lambda: zeros @ layer.group_sums,
            "high_precision": lambda: tail(high),
            "two_adds": lambda: a + b + c,
            "one_pass_add": lambda: combine(a, b, c),
        },
        repeats=40,
    )
    primary = torch.cuda.current_stream()
    auxiliary = torch.cuda.Stream()

    def run(parallel=False, fused=False, packing=quantize_pack):
        lo, hi = rotate(layer, x)
        if parallel:
            auxiliary.wait_stream(primary)
            with torch.cuda.stream(auxiliary):
                extra = tail(hi)
        activation, factors, correction = packing(lo)
        main = project(activation, factors)
        residual = correction @ layer.group_sums
        if not fused:
            main = main + residual
        if parallel:
            primary.wait_stream(auxiliary)
            extra.record_stream(primary)
        else:
            extra = tail(hi)
        out = combine(main, residual, extra) if fused else main + extra
        return out.reshape(*x.shape[:-1], layer.out_features)

    def chunked(chunks, parallel):
        lo, hi = rotate(layer, x)
        if lo.shape[0] % (chunks * 256):
            raise ValueError("Each chunk must contain complete 256-row tiles")
        output = x.new_empty(lo.shape[0], layer.out_features)
        if parallel:
            auxiliary.wait_stream(primary)
        for values, extra, target in zip(lo.chunk(chunks), hi.chunk(chunks), output.chunk(chunks)):
            if parallel:
                with torch.cuda.stream(auxiliary):
                    activation, factors, correction = quantize_pack(values)
                primary.wait_stream(auxiliary)
                for tensor in (activation, factors, correction):
                    tensor.record_stream(primary)
            else:
                activation, factors, correction = quantize_pack(values)
            main = project(activation, factors)
            residual = correction @ layer.group_sums
            count = target.numel()
            _combine[(triton.cdiv(count, 1024),)](main, residual, tail(extra), target, count, 1024)
        return output.reshape(*x.shape[:-1], layer.out_features)

    paths = {
        "fp16": lambda: F.linear(x, weight, bias),
        "original": lambda: layer(x),
        "serial": run,
        "dual": lambda: run(parallel=True),
        "one_pass_add": lambda: run(fused=True),
        "dual_one_pass": lambda: run(parallel=True, fused=True),
        "tuned_serial": lambda: run(fused=True, packing=selected),
        "tuned_dual": lambda: run(parallel=True, fused=True, packing=selected),
        "serial_2": lambda: chunked(2, False),
        "pipeline_2": lambda: chunked(2, True),
        "serial_4": lambda: chunked(4, False),
        "pipeline_4": lambda: chunked(4, True),
    }
    expected = layer(x)
    if not torch.isfinite(expected).all():
        raise ValueError("Nonfinite reference")
    excluded = {}
    for name, path in list(paths.items()):
        if name == "fp16":
            continue
        actual = path()
        if name.startswith(("serial_", "pipeline_")) and not torch.equal(actual, expected):
            if not torch.isfinite(actual).all():
                raise ValueError(f"Nonfinite result in {name}")
            excluded[name] = {
                "different_elements": (actual != expected).sum().item(),
                "max_abs": (actual.float() - expected.float()).abs().max().item(),
                "matches_chunked_serial": torch.equal(actual, chunked(int(name[-1]), False)),
            }
            del paths[name]
        else:
            torch.testing.assert_close(actual, expected, atol=0, rtol=0, msg=name)
    timings = benchmark(paths, warmup=15, repeats=80)
    comparisons = {}
    for base, test in [
        ("serial", "dual"),
        ("serial", "one_pass_add"),
        ("one_pass_add", "dual_one_pass"),
        ("tuned_serial", "tuned_dual"),
        ("original", "tuned_serial"),
        ("original", "tuned_dual"),
        ("serial_2", "pipeline_2"),
        ("serial_4", "pipeline_4"),
        ("one_pass_add", "pipeline_2"),
        ("one_pass_add", "pipeline_4"),
    ]:
        if base in timings and test in timings:
            comparisons[base + "_to_" + test] = interval(timings[base], timings[test])
    return {
        "input": list(x.shape),
        "timed_int4_paths_exact": True,
        "excluded_paths": excluded,
        "tile_search": search,
        "selected": best,
        "stages": stages,
        "timings": timings,
        "wall_savings_pct_ci95": comparisons,
    }


@torch.no_grad()
def main(args):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    calibration = args.calibration
    metadata = json.loads((calibration / "run.json").read_text())
    if metadata["status"] != "complete" or not metadata["checkpoint_probe_exact"]:
        raise ValueError("Expected verified calibration checkpoint")
    model = load_transformer(calibration / "transformer", "cuda").eval()
    names = ["transformer_blocks.0." + part for part in ("attn1.to_q", "attn1.to_out.0", "ff.net.0.proj")]
    inputs = {}
    hooks = [
        model.get_submodule(name).register_forward_pre_hook(
            lambda module, values, name=name: inputs.update({name: values[0].detach().clone()})
        )
        for name in names
    ]
    teacher = torch.load(args.teacher_cache, map_location="cpu", weights_only=True, mmap=True)
    positional, keywords = teacher["states"][0]
    model(*tree_to(positional, "cuda"), **tree_to(keywords, "cuda"))
    for hook in hooks:
        hook.remove()
    packer = load_packer(args.reference)
    specs = json.loads((calibration / "integer_codes/codes.json").read_text())["layers"]
    files = ["benchmark_overlap.py", "benchmark_native.py", "native_int4.py", "fused_activation.py"]
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "plan_sha256": metadata["plan_sha256"],
        "status": "running",
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files
        },
        "layers": {},
    }
    with (
        safe_open(str(calibration / "integer_codes/codes.safetensors"), framework="pt", device="cuda") as codes,
        safe_open(
            str(args.model / "transformer/diffusion_pytorch_model.safetensors"), framework="pt", device="cuda"
        ) as original,
    ):
        for name in names:
            spec = specs[name]
            layer = PackedW4A4Probe(
                model.get_submodule(name),
                unpack_int4(codes.get_tensor(name + ".codes"), spec["shape"][1]),
                codes.get_tensor(name + ".scales"),
                spec,
                packer,
                fused_activation=True,
            ).eval()
            weight = original.get_tensor(name + ".weight").half()
            bias = original.get_tensor(name + ".bias").half() if name + ".bias" in original.keys() else None
            result = measure(layer, inputs[name], weight, bias)
            report["layers"][name] = result
            print(name, {k: round(v["wall_ms"]["median"], 5) for k, v in result["timings"].items()}, flush=True)
    report["status"] = "complete"
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["calibration", "model", "teacher-cache", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path(__file__).parent / "work/DiRotQ")
    main(parser.parse_args())
