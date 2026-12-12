"""Compare packed PixArt projections with the same FP16 workload on an idle GPU."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from benchmark_native import error_metrics
from benchmark_overlap import combine
from calibration import tree_to
from dirotq_plugin import load_transformer
from gptq_codes import unpack_int4
from native_int4 import PackedW4A4Probe, gemm, load_packer
from nunchaku.ops.gemm import svdq_gemm_w4a4_cuda
from safetensors import safe_open
from torch.nn import functional as F


@triton.jit
def _pack_residual(H, C, OUT, STRIDE: tl.constexpr, HIGH: tl.constexpr, GROUPS: tl.constexpr, R: tl.constexpr):
    # Each warp tile stores eight FP32 registers per lane, ordered by MMA fragment.
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    block = i // (R * 256)
    tile = i % (R * 256) // 4096
    lane = i % 32
    reg = (i // 32) % 8
    row = block * 256 + (i // 256) % 16 * 16 + (reg // 2 % 2) * 8 + lane // 4
    col = tile * 16 + (reg // 4) * 8 + (lane % 4) * 2 + reg % 2
    high = tl.load(H + row * STRIDE + col, col < HIGH, 0.0)
    offset = col - HIGH
    correction = tl.load(C + row * GROUPS + offset, (offset >= 0) & (offset < GROUPS), 0.0)
    tl.store(OUT + i, tl.where(col < HIGH, high, correction).to(tl.float32))


def pack_residual(high, correction, rank):
    rows, width = high.shape
    if rows % 256 or rank % 16 or high.stride(1) != 1 or not correction.is_contiguous():
        raise ValueError("Expected complete PixArt tiles with contiguous channels")
    result = torch.empty((rows, rank), device=high.device, dtype=torch.float32)
    _pack_residual[(rows * rank // 1024,)](high, correction, result, high.stride(0), width, correction.size(1), rank)
    return result


class Projection:
    def __init__(self, layers, packer):
        self.first = layers[0]
        for other in layers[1:]:
            if (other.group, other.high) != (self.first.group, self.first.high):
                raise ValueError("Incompatible activation splits")
            torch.testing.assert_close(other.rotation, self.first.rotation, rtol=0, atol=0)
        self.weight = torch.cat([layer.qweight for layer in layers])
        self.outputs = self.weight.size(0)
        self.scales = torch.cat([layer.wscales.flatten() for layer in layers]).view(-1, self.outputs)
        self.bias = torch.cat(
            [
                layer.bias if layer.bias is not None else layer.tail_weight.new_zeros(layer.out_features)
                for layer in layers
            ]
        )
        self.packed_bias = packer.pack_scale(self.bias[:, None], group_size=-1)
        self.tail = torch.cat([layer.tail_weight for layer in layers])
        self.sums = torch.cat([layer.group_sums for layer in layers], dim=1)
        self.pad = (-(self.sums.size(0) + self.tail.size(1))) % 16
        self.branch = F.pad(torch.cat([self.tail, self.sums.T], dim=1), (0, self.pad))
        self.rank = self.branch.size(1)
        self.up = packer.pack_lowrank_weight(self.branch, down=False)
        self.factors = [1.0] * (self.rank // 16)

    def forward(self, x, mode):
        activation, scales, correction, high, rows = self.first.prepare(x)
        if rows != activation.size(0):
            raise ValueError("This benchmark uses whole tiles only")
        if mode == "epilogue":
            residual = pack_residual(high, correction, self.rank)
            out = high.new_empty(rows, self.outputs)
            svdq_gemm_w4a4_cuda(
                activation,
                self.weight,
                out=out,
                ascales=scales,
                wscales=self.scales,
                lora_act_in=residual,
                lora_up=self.up,
                lora_scales=self.factors,
                bias=self.packed_bias,
            )
            return out
        base = gemm(activation, self.weight, scales, self.scales, rows, self.outputs)
        if mode == "addmm":
            values = F.pad(torch.cat([high, correction], dim=1), (0, self.pad))
            return base + F.linear(values, self.branch, self.bias)
        if mode == "separate":
            return combine(base, correction @ self.sums, F.linear(high, self.tail, self.bias))
        raise ValueError(mode)


def measure(functions, loops=10, repeats=40):
    for fn in functions.values():
        for _ in range(10):
            fn()
    torch.cuda.synchronize()
    times = {name: [] for name in functions}
    rng = np.random.default_rng(42)
    for _ in range(repeats):
        for name in rng.permutation(list(functions)):
            fn = functions[name]
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(loops):
                fn()
            torch.cuda.synchronize()
            times[name].append((time.perf_counter() - start) * 1000 / loops)
    idx = rng.integers(repeats, size=(5000, repeats))
    baseline = np.asarray(times["fp16"])
    result = {}
    for name, values in times.items():
        samples = np.asarray(values)
        speedups = np.median(baseline[idx], axis=1) / np.median(samples[idx], axis=1)
        result[name] = {
            "median_ms": float(np.median(samples)),
            "speedup": float(np.median(baseline) / np.median(samples)),
            "speedup_ci95": np.quantile(speedups, [0.025, 0.975]).tolist(),
            "samples_ms": values,
        }
    return result


def compare(layers, packer, x, weight, bias):
    projection = Projection(layers, packer)
    flat = x.reshape(-1, x.size(-1)).contiguous()
    functions = {"fp16": lambda: F.linear(flat, weight, bias)}
    for mode in ("separate", "addmm", "epilogue"):
        functions[mode] = lambda mode=mode: projection.forward(flat, mode)

    reference = torch.cat([layer(flat) for layer in layers], dim=1)
    fp = functions["fp16"]()
    errors = {}
    for name, fn in functions.items():
        output = fn()
        errors[name] = {"vs_native": error_metrics(output, reference), "vs_fp16": error_metrics(output, fp)}
        if name != "fp16" and (
            not torch.isfinite(output).all() or errors[name]["vs_native"]["relative_rmse"] >= 0.002
        ):
            raise RuntimeError(f"{name}: {errors[name]}")
    eager = measure(functions)
    captures = {}
    for name, fn in functions.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            replay_output = fn()
        replay_output.zero_()
        graph.replay()
        torch.testing.assert_close(replay_output, fn(), rtol=0, atol=0)
        captures[name] = graph, replay_output
    replay = measure({name: graph.replay for name, (graph, _) in captures.items()})
    return {
        "shape": list(flat.shape),
        "outputs": projection.outputs,
        "rank": projection.rank,
        "errors": errors,
        "eager": eager,
        "graph": replay,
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
    blocks = {
        "qkv": ["attn1.to_q", "attn1.to_k", "attn1.to_v"],
        "ff_up": ["ff.net.0.proj"],
        "attn_out": ["attn1.to_out.0"],
    }
    prefix = "transformer_blocks.0."
    inputs = {}
    hooks = [
        model.get_submodule(prefix + name).register_forward_pre_hook(
            lambda module, values, name=name: inputs.update({name: values[0].detach().clone()})
        )
        for parts in blocks.values()
        for name in parts
    ]
    teacher = torch.load(args.teacher_cache, map_location="cpu", weights_only=True, mmap=True)
    positional, keywords = teacher["states"][0]
    model(*tree_to(positional, "cuda"), **tree_to(keywords, "cuda"))
    for hook in hooks:
        hook.remove()
    packer = load_packer(args.reference)
    specs = json.loads((calibration / "integer_codes/codes.json").read_text())["layers"]
    files = ["benchmark_epilogue.py", "benchmark_overlap.py", "native_int4.py", "fused_activation.py"]
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "plan_sha256": metadata["plan_sha256"],
        "status": "running",
        "method": "40 interleaved rounds of 10 calls, synchronized wall ms per projection, same contiguous input",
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
        for group, parts in blocks.items():
            layers, weights, biases = [], [], []
            x = inputs[parts[0]]
            for part in parts:
                torch.testing.assert_close(inputs[part], x, atol=0, rtol=0)
                name = prefix + part
                spec = specs[name]
                layers.append(
                    PackedW4A4Probe(
                        model.get_submodule(name),
                        unpack_int4(codes.get_tensor(name + ".codes"), spec["shape"][1]),
                        codes.get_tensor(name + ".scales"),
                        spec,
                        packer,
                        fused_activation=True,
                    ).eval()
                )
                weights.append(original.get_tensor(name + ".weight").half())
                if name + ".bias" in original.keys():
                    biases.append(original.get_tensor(name + ".bias").half())
            result = compare(layers, packer, x, torch.cat(weights), torch.cat(biases) if biases else None)
            report["layers"][group] = result
            for key in ("eager", "graph"):
                print(group, key, {k: round(v["median_ms"], 5) for k, v in result[key].items()}, flush=True)
            print("epilogue", result["errors"]["epilogue"], flush=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    report["status"] = "complete"
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["calibration", "model", "teacher-cache", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path(__file__).parent / "work/DiRotQ")
    with torch.cuda.stream(torch.cuda.Stream()):
        main(parser.parse_args())
