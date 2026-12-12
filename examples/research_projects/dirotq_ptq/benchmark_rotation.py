"""A100 rotation ablations for the calibrated PixArt-Sigma 1024 preset."""

import argparse
import copy
import hashlib
import importlib
import json
import time
from pathlib import Path

import torch
import triton
import triton.language as tl
from benchmark_epilogue import Projection, measure
from benchmark_hybrid import HybridUp
from benchmark_native import error_metrics
from calibration import Moments, replay, tree_to
from dirotq_plugin import load_transformer
from dirotq_plugin.runtime import DiRotQLinear
from fused_activation import quantize_pack
from gptq_codes import unpack_int4
from native_int4 import PackedW4A4Probe, load_packer
from reference import load_reference
from safetensors import safe_open
from torch.nn import functional as F


@triton.jit
def _reorder(X, ORDER, H, Y, MIX: tl.constexpr):
    group = tl.program_id(1)
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.arange(0, 64)
    channels = tl.load(ORDER + group * 64 + col)
    x = tl.load(X + row[:, None] * 1152 + channels[None, :])
    if MIX:
        if group < 15:
            block = tl.load(H + col[:, None] * 64 + col[None, :])
            x = tl.dot(x, block).to(tl.float16)
    tl.store(Y + row[:, None] * 1152 + group * 64 + col[None, :], x)


def transform(x, order, matrix, mix):
    flat = x.reshape(-1, 1152)
    if flat.size(0) % 256 or not flat.is_contiguous() or flat.dtype != torch.float16:
        raise ValueError("Expected full FP16 tiles with contiguous channels")
    rotated = torch.empty_like(flat)
    _reorder[(flat.shape[0] // 32, 18)](flat, order, matrix, rotated, mix, num_warps=4)
    return rotated


class RotatedProbe(PackedW4A4Probe):
    def prepare(self, x):
        flat = x.reshape(-1, self.in_features)
        if self.mode == "folded":
            grouped = flat.reshape(-1, self.heads, 72)
            low, high = grouped[:, :, :63], grouped[:, :, 63:].reshape(flat.size(0), -1)
        else:
            if self.mode == "int8":
                scales = self.int8.compute_scale_x_fast(flat)
                y = self.int8.int8_rotation_forward(flat, self.u8, self.scale_u, scale_x=scales).half()
            else:
                y = transform(flat, self.order, self.block, self.mode == "hadamard")
            low, high = y[:, :960].reshape(-1, 15, 64), y[:, 960:]
        return *quantize_pack(low), high, flat.size(0)


def existing(layer, name, codes, specs, packer, mode):
    spec = specs[name]
    cls = PackedW4A4Probe if mode == "dense" else RotatedProbe
    probe = cls(
        layer,
        unpack_int4(codes.get_tensor(name + ".codes"), spec["shape"][1]),
        codes.get_tensor(name + ".scales"),
        spec,
        packer,
        fused_activation=True,
    )
    probe.mode = mode
    if mode == "int8":
        probe.int8 = importlib.import_module("speedup.kernels.int8_rotation")
        probe.u8, probe.scale_u = probe.int8.quantize_U_int8(probe.rotation)
    return probe.eval()


def structured(linears, hessian, reference, packer, mix):
    # Keep the 192 channels with the largest input second moments in FP16.
    order = hessian.diagonal().argsort()
    order = torch.cat((order[:960].sort().values, order[960:].sort().values))
    block = torch.ones(1, 1, device="cuda")
    for _ in range(6):
        block = torch.kron(block, block.new_tensor([[1, 1], [1, -1]]))
    signs = torch.randint(2, (64,), generator=torch.Generator().manual_seed(42)).cuda() * 2 - 1
    block = (signs[:, None] * block / 8).contiguous()
    rotation = torch.eye(1152, device="cuda")[:, order].contiguous()
    if mix:
        rotation[:, :960] = rotation[:, :960].reshape(-1, 64).matmul(block).reshape(1152, 960)
    h = rotation.T @ hessian @ rotation
    damping = 0.01 * max(1.0, (h.diagonal().mean() / h.diagonal()[:960].mean().clamp_min(1e-12)).item())
    layers = []
    for original in linears:
        weights = original.weight.float() @ rotation
        w = weights[:, :960].contiguous()
        result = reference.gptq._gptq_quantize_layer(
            w, h[:960, :960].contiguous(), 4, 64, True, damping, 128, 3, "cuda"
        )
        if result is None:
            raise RuntimeError("Structured GPTQ failed")
        scales = w.reshape(w.size(0), 15, 64).abs().amax(-1).clamp_min(1e-5) / 7
        expanded = scales.repeat_interleave(64, dim=1)
        codes = (result / expanded).round().to(torch.int8)
        if not torch.equal(codes.float() * expanded, result) or codes.min() < -8 or codes.max() > 7:
            raise ValueError("Invalid structured GPTQ codes")
        layer = DiRotQLinear(original, rotation.half(), bits=4, group_size=64, high_channels=192, symmetric=False)
        layer.weight.copy_(torch.cat((result, weights[:, 960:]), dim=1).half())
        probe = RotatedProbe(layer, codes, scales, {"group_size": 64}, packer, fused_activation=True)
        probe.mode = "hadamard" if mix else "permutation"
        probe.order, probe.block = order.int(), block.half()
        layers.append(probe.eval())
    return layers


def fold_value(attention, rotation):
    # SDPA mixes tokens within each head. Move the channel transform into V and its bias.
    qkv = attention.to_qkv
    value_weight = qkv.weight[2304:]
    value_weight.copy_(
        torch.bmm(rotation.float().transpose(1, 2), value_weight.reshape(16, 72, -1).float()).reshape_as(value_weight)
    )
    if qkv.bias is not None:
        bias = qkv.bias[2304:]
        bias.copy_(torch.einsum("hd,hde->he", bias.reshape(16, 72).float(), rotation.float()).flatten())


def compare_attention(attn, x, layer, name, codes, specs, packer):
    online, folded = copy.deepcopy(attn), copy.deepcopy(attn)
    online.to_out[0] = HybridUp(existing(layer, name, codes, specs, packer, "dense"), packer)
    folded.to_out[0] = HybridUp(existing(layer, name, codes, specs, packer, "folded"), packer)
    fold_value(folded, layer.rotation)
    methods = {"fp16": lambda: attn(x), "online": lambda: online(x), "folded": lambda: folded(x)}
    baseline, ref = attn(x), online(x)
    errors = {k: error_metrics(fn(), baseline) for k, fn in methods.items()}
    return {
        "vs_fp16": errors,
        "fold_vs_online": error_metrics(folded(x), ref),
        "timing": measure(methods, loops=3, repeats=30),
    }


def projection_test(x, names, originals, quantized, hessian, codes, specs, packer, reference):
    weight = torch.cat([m.weight for m in originals])
    bias = torch.cat([m.bias for m in originals]) if originals[0].bias is not None else None
    flat = x.reshape(-1, 1152).contiguous()
    methods = {"fp16": lambda: F.linear(flat, weight, bias)}
    errors = {}
    target = methods["fp16"]()
    for mode in ("dense", "int8", "hadamard", "permutation"):
        if mode in ("dense", "int8"):
            probes = [existing(quantized.get_submodule(name), name, codes, specs, packer, mode) for name in names]
        else:
            probes = structured(originals, hessian, reference, packer, mode == "hadamard")
            probe = probes[0]
            actual = transform(flat, probe.order, probe.block, mode == "hadamard")
            torch.testing.assert_close(actual, flat @ probe.rotation, atol=0.004, rtol=0.001)
        proj = Projection(probes, packer)
        methods[mode] = lambda proj=proj: proj.forward(flat, "epilogue")
        output = methods[mode]()
        separate = torch.cat([probe(flat) for probe in probes], dim=1)
        residual = error_metrics(output, separate)
        if not torch.isfinite(output).all() or residual["relative_rmse"] > 0.002:
            raise RuntimeError(f"Invalid {mode} epilogue: {residual}")
        errors[mode] = {"vs_fp16": error_metrics(output, target), "vs_separate": residual}
    return {"timing": measure(methods), "errors": errors}


def collect(model, teacher):
    moments = Moments()
    for index, block in enumerate(model.transformer_blocks):
        moments.attach(block.ff.net[0].proj, f"transformer_blocks.{index}.ff.net.0.proj")
    moments.attach(model.transformer_blocks[0].attn1.to_qkv, "qkv")
    indices = [20 * i + (7 * i) % 20 for i in range(128)]
    try:
        replay(model, [teacher["states"][i] for i in indices])
    finally:
        moments.close()
    return {key: value * 2 for key, value in moments.normalized().items()}, indices


@torch.no_grad()
def main(args):
    from diffusers import PixArtTransformer2DModel

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reference = load_reference(args.reference)
    packer = load_packer(args.reference)
    calibration = args.calibration
    metadata = json.loads((calibration / "run.json").read_text())
    if metadata["status"] != "complete" or not metadata["checkpoint_probe_exact"]:
        raise ValueError("Invalid calibration")
    teacher = torch.load(args.teacher_cache, map_location="cpu", weights_only=True, mmap=True)
    model = (
        PixArtTransformer2DModel.from_pretrained(
            args.model / "transformer", torch_dtype=torch.float16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    model.fuse_qkv_projections()
    head = model.transformer_blocks[0]
    if head.attn1.heads != 16 or head.attn1.to_qkv.weight.shape != (3456, 1152):
        raise ValueError("Unexpected PixArt dimensions")
    start = time.perf_counter()
    hessians, indices = collect(model, teacher)
    path = args.teacher_cache.parent / "rotation_hessians_128_v1.pt"
    torch.save({"hessians": hessians, "indices": indices, "plan": metadata["plan_sha256"]}, path)
    print("Moments saved", len(hessians), flush=True)
    inputs = {}
    handles = [
        mod.register_forward_pre_hook(lambda m, v, key=key: inputs.update({key: v[0].detach().clone()}))
        for key, mod in [("qkv", head.attn1.to_qkv), ("ff", head.ff.net[0].proj)]
    ]
    a, k = teacher["states"][19]
    model(*tree_to(a, "cuda"), **tree_to(k, "cuda"))
    for hook in handles:
        hook.remove()
    report = {
        "status": "running",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "plan_sha256": metadata["plan_sha256"],
        "teacher_indices": indices,
        "probe_index": 19,
        "moments_and_probe_s": time.perf_counter() - start,
        "author": reference.commit,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    quantized = load_transformer(calibration / "transformer", "cuda").eval()
    specs = json.loads((calibration / "integer_codes/codes.json").read_text())["layers"]
    prefix = "transformer_blocks.0."
    with safe_open(str(calibration / "integer_codes/codes.safetensors"), framework="pt", device="cuda") as codes:
        for key, parts in [("ff", ["ff.net.0.proj"]), ("qkv", ["attn1.to_q", "attn1.to_k", "attn1.to_v"])]:
            names = [prefix + p for p in parts]
            result = projection_test(
                inputs[key],
                names,
                [model.get_submodule(n) for n in names],
                quantized,
                hessians[names[0] if key == "ff" else "qkv"].cuda(),
                codes,
                specs,
                packer,
                reference,
            )
            report[key] = result
            print(key, {k: round(v["median_ms"], 5) for k, v in result["timing"].items()}, flush=True)
            print(
                "errors", {k: round(v["vs_fp16"]["relative_rmse"], 6) for k, v in result["errors"].items()}, flush=True
            )
        name = prefix + "attn1.to_out.0"
        result = compare_attention(
            head.attn1, inputs["qkv"], quantized.get_submodule(name), name, codes, specs, packer
        )
        report["attention"] = result
        print(
            "attention", {k: v["median_ms"] for k, v in result["timing"].items()}, result["fold_vs_online"], flush=True
        )
    report["status"] = "complete"
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def arguments():
    parser = argparse.ArgumentParser()
    for name in ["calibration", "model", "teacher-cache", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path(__file__).parent / "work/DiRotQ")
    return parser.parse_args()


if __name__ == "__main__":
    main(arguments())
