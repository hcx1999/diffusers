import argparse
import json
import tempfile
from pathlib import Path

import torch
from backend import environment, profile_fp8, quantization_config
from protocol import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/synthetic_sd3_probe")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    info = environment()
    from diffusers import SD3Transformer2DModel

    torch.manual_seed(0)
    model = (
        SD3Transformer2DModel(
            sample_size=16,
            patch_size=2,
            in_channels=16,
            out_channels=16,
            num_layers=2,
            attention_head_dim=64,
            num_attention_heads=4,
            joint_attention_dim=256,
            caption_projection_dim=256,
            pooled_projection_dim=256,
            pos_embed_max_size=16,
        )
        .eval()
        .half()
    )
    kwargs = {
        "hidden_states": torch.randn(2, 16, 16, 16, device="cuda", dtype=torch.float16),
        "encoder_hidden_states": torch.randn(2, 32, 256, device="cuda", dtype=torch.float16),
        "pooled_projections": torch.randn(2, 256, device="cuda", dtype=torch.float16),
        "timestep": torch.ones(2, device="cuda", dtype=torch.float16),
        "return_dict": False,
    }
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        model.save_pretrained(tmp)
        reference = model.to("cuda")(**kwargs)[0]
        model = SD3Transformer2DModel.from_pretrained(
            tmp,
            torch_dtype=torch.float16,
            device_map="cuda",
            quantization_config=quantization_config(),
        ).eval()
        result = model(**kwargs)[0]
        assert torch.isfinite(result).all(), "Non-finite FP8 output"
        assert reference.shape == result.shape
        inventory = [
            {"name": n, "type": type(m.weight).__name__, "storage": str(m.weight.qdata.dtype)}
            for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and hasattr(m.weight, "qdata")
        ]
        assert inventory, "No FP8 weights"
        evidence = profile_fp8(lambda: model(**kwargs), out)
    report = {
        "scope": "Random tiny SD3Transformer2DModel only; NOT pretrained SD3, NOT generation quality or speedup",
        "environment": info,
        "quantized_linears": inventory,
        "mean_abs_output_difference": (reference - result).float().abs().mean().item(),
        "output_shape": list(result.shape),
        "fp8_kernel_count": len(evidence["fp8_cuda_kernels"]),
    }
    write_json(out / "probe.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("environment", "quantized_linears")}, indent=2))


if __name__ == "__main__":
    main()
