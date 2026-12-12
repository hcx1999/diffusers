import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import torch
from calibration import tree_to
from dirotq_plugin import load_transformer
from gptq_codes import unpack_int4
from native_int4 import PackedW4A4Probe, gemm, load_packer
from safetensors import safe_open
from safetensors.torch import load_file
from smoke import write_json


def error_metrics(actual, expected):
    error = actual.float() - expected.float()
    return {
        "mse": error.square().mean().item(),
        "max_abs": error.abs().max().item(),
        "relative_rmse": (
            error.square().mean().sqrt() / expected.float().square().mean().sqrt().clamp(min=1e-12)
        ).item(),
    }


def benchmark(functions, warmup=10, repeats=30):
    for function in functions.values():
        for _ in range(warmup):
            function()
    torch.cuda.synchronize()
    timings = {name: {"cuda_ms": [], "wall_ms": []} for name in functions}
    rng = np.random.default_rng(42)
    for _ in range(repeats):
        for name in rng.permutation(list(functions)):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            before = time.perf_counter()
            start.record()
            functions[name]()
            stop.record()
            torch.cuda.synchronize()
            timings[name]["wall_ms"].append((time.perf_counter() - before) * 1000)
            timings[name]["cuda_ms"].append(start.elapsed_time(stop))
    return {
        name: {
            kind: {"median": float(np.median(values)), "p90": float(np.quantile(values, 0.9)), "samples": values}
            for kind, values in data.items()
        }
        for name, data in timings.items()
    }


def speedup_interval(timings):
    baseline = np.array(timings["fp16_linear"]["wall_ms"]["samples"])
    native = np.array(timings["native_complete_layer"]["wall_ms"]["samples"])
    indices = np.random.default_rng(42).integers(len(baseline), size=(10000, len(baseline)))
    ratios = np.median(baseline[indices], axis=1) / np.median(native[indices], axis=1)
    return np.quantile(ratios, [0.025, 0.975]).tolist()


@torch.no_grad()
def main(args):
    import triton

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    calibration = json.loads((args.calibration / "run.json").read_text())
    if calibration["status"] != "complete" or not calibration["checkpoint_probe_exact"]:
        raise ValueError("Calibration checkpoint has not passed its equivalence probes")
    transformer = load_transformer(args.calibration / "transformer", "cuda").eval()
    modules = dict(transformer.named_modules())
    selected = [
        "transformer_blocks.0.attn1.to_q",
        "transformer_blocks.0.attn1.to_out.0",
        "transformer_blocks.0.ff.net.0.proj",
    ]
    inputs = {}
    handles = [
        modules[name].register_forward_pre_hook(
            lambda module, values, name=name: inputs.update({name: values[0].detach().clone()})
        )
        for name in selected
    ]
    teacher = torch.load(args.teacher_cache, map_location="cpu", weights_only=True)
    a, k = teacher["states"][0]
    transformer(*tree_to(a, "cuda"), **tree_to(k, "cuda"))
    del teacher
    for handle in handles:
        handle.remove()
    code_path = args.calibration / "integer_codes/codes.safetensors"
    codes = load_file(str(code_path), device="cuda")
    specs = json.loads((args.calibration / "integer_codes/codes.json").read_text())["layers"]
    packer = load_packer(args.reference)
    report = {
        "status": "benchmarking",
        "scope": "single calibrated layers; not pipeline latency or deployed image quality",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "nunchaku": importlib.metadata.version("nunchaku"),
        "triton": triton.__version__,
        "cuda_runtime": torch.version.cuda,
        "plan_sha256": calibration["plan_sha256"],
        "integer_checkpoint_sha256": hashlib.sha256(code_path.read_bytes()).hexdigest(),
        "settings": {
            "warmup": 10,
            "repeats": 30,
            "order": "randomized interleaved",
            "dtype": "float16",
            "tf32": False,
        },
        "numerical_gate": "finite outputs and relative layer RMSE below 0.01; not an image-quality margin",
        "differences_from_reference": [
            "weight scales cast from FP32 to FP16 for native kernel",
            "grouped native INT4 accumulation and separate FP16 tail/zero-point correction",
        ],
        "source_sha256": {
            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ["benchmark_native.py", "native_int4.py", "fused_activation.py"]
        },
        "layers": [],
    }
    for name in selected:
        layer, x = modules[name], inputs[name]
        spec = specs[name]
        adapter = PackedW4A4Probe(
            layer, unpack_int4(codes[name + ".codes"], spec["shape"][1]), codes[name + ".scales"], spec, packer
        ).eval()
        with safe_open(
            str(args.model / "transformer/diffusion_pytorch_model.safetensors"), framework="pt", device="cuda"
        ) as original:
            original_weight = original.get_tensor(name + ".weight").half()
            original_bias = original.get_tensor(name + ".bias").half() if name + ".bias" in original.keys() else None
        original_prepared = adapter.prepare(x)
        original_native = adapter(x)
        adapter.fused_activation = True
        fused_prepared = adapter.prepare(x)
        for original_tensor, fused_tensor in zip(original_prepared[:-1], fused_prepared[:-1]):
            torch.testing.assert_close(original_tensor, fused_tensor, atol=0, rtol=0)
        expected, actual = layer(x), adapter(x)
        torch.testing.assert_close(actual, original_native, atol=0, rtol=0)
        if not torch.isfinite(actual).all():
            raise RuntimeError(f"Nonfinite native output: {name}")
        errors = error_metrics(actual, expected)
        if errors["relative_rmse"] >= 0.01:
            report.update(status="failed_numerical_gate", failed_layer=name, error_vs_fake_quant=errors)
            write_json(args.output / "benchmark.json", report)
            raise RuntimeError(f"Native layer exceeded the numerical feasibility threshold: {name}")
        activation, scales, correction, high, rows = adapter.prepare(x)

        def native_fused():
            adapter.fused_activation = True
            return adapter(x)

        def native_unfused():
            adapter.fused_activation = False
            return adapter(x)

        functions = {
            "fp16_linear": lambda: torch.nn.functional.linear(x, original_weight, original_bias),
            "fake_quant_layer": lambda: layer(x),
            "native_complete_layer": native_fused,
            "native_unfused_layer": native_unfused,
            "native_gemm_only": lambda: gemm(
                activation, adapter.qweight, scales, adapter.wscales, activation.shape[0], adapter.out_features
            ),
        }
        timings = benchmark(functions)
        entry = {
            "name": name,
            "input_shape": list(x.shape),
            "weight_shape": list(layer.weight.shape),
            "group_size_original": spec["group_size"],
            "low_precision_channels": spec["shape"][1],
            "high_precision_channels": adapter.tail_weight.shape[1],
            "native_low_width_padded": adapter.padded_width,
            "error_vs_fake_quant": errors,
            "fused_activation_bit_exact": True,
            "timings": timings,
            "fp16_parameter_bytes": sum(
                t.numel() * t.element_size() for t in [original_weight, original_bias] if t is not None
            ),
            "native_buffer_bytes_including_rotation": sum(t.numel() * t.element_size() for t in adapter.buffers()),
            "complete_layer_speedup": timings["fp16_linear"]["wall_ms"]["median"]
            / timings["native_complete_layer"]["wall_ms"]["median"],
            "complete_layer_speedup_ci95": speedup_interval(timings),
        }
        adapter.fused_activation = True
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profile:
            adapter(x)
            torch.cuda.synchronize()
        entry["cuda_kernel_names"] = sorted(
            {event.name for event in profile.events() if "CUDA" in str(event.device_type)}
        )
        report["layers"].append(entry)
        write_json(args.output / "benchmark.json", report)
        print(
            json.dumps({key: entry[key] for key in ["name", "error_vs_fake_quant", "complete_layer_speedup"]}),
            flush=True,
        )
    report["status"] = "complete"
    write_json(args.output / "benchmark.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["calibration", "model", "teacher-cache", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path(__file__).parent / "work/DiRotQ")
    main(parser.parse_args())
