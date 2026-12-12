import inspect
import json
from pathlib import Path

import torch
from torch.nn import functional as F


def pack_int4(codes):
    if codes.min() < -8 or codes.max() > 7:
        raise ValueError("INT4 codes are out of range")
    codes = F.pad(codes.to(torch.int16), (0, codes.shape[-1] % 2)) & 15
    return (codes[..., ::2] | (codes[..., 1::2] << 4)).to(torch.uint8)


def unpack_int4(packed, width):
    values = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)[..., :width].to(torch.int16)
    return torch.where(values >= 8, values - 16, values).to(torch.int8)


class CaptureGPTQCodes:
    """Observe the pinned author's GPTQ result without changing its arithmetic."""

    def __init__(self, reference, model):
        self.reference = reference
        self.layers = {
            name: layer for name, layer in model.named_modules() if isinstance(layer, reference.quant.ActQuantWrapper)
        }
        self.names = list(self.layers)
        self.tensors, self.specs = {}, {}
        self.index = 0

    def __enter__(self):
        self.original = self.reference.gptq._gptq_quantize_layer
        signature = inspect.signature(self.original)

        def capture(*args, **kwargs):
            arguments = signature.bind(*args, **kwargs)
            arguments.apply_defaults()
            p = arguments.arguments
            if p["bits"] != 4 or not p["sym"] or p["nvfp4"]:
                raise ValueError("Only symmetric INT4 GPTQ weight codes are supported")
            result = self.original(*args, **kwargs)
            if result is None:
                raise RuntimeError("GPTQ failed before an integer checkpoint could be captured")
            name = self.names[self.index]
            self.index += 1
            weight = p["W"].float()
            width = weight.shape[1]
            group = p["groupsize"] if 0 < p["groupsize"] < width else width
            grouped = F.pad(weight, (0, (-width) % group)).reshape(weight.shape[0], -1, group)
            scales = grouped.abs().amax(-1).clamp(min=1e-5) / 7
            expanded = scales.repeat_interleave(group, dim=1)[:, :width]
            codes = (result / expanded).round().to(torch.int8)
            if not torch.equal(codes.float() * expanded, result):
                raise RuntimeError(f"Captured integer representation changed GPTQ output: {name}")
            self.tensors[name + ".codes"] = pack_int4(codes).cpu()
            self.tensors[name + ".scales"] = scales.cpu().contiguous()
            self.specs[name] = {
                "shape": list(weight.shape),
                "group_size": group,
                "encoding": "signed_int4_low_nibble_first",
            }
            return result

        self.reference.gptq._gptq_quantize_layer = capture
        return self

    def __exit__(self, *exc):
        self.reference.gptq._gptq_quantize_layer = self.original

    def validate(self):
        if self.index != len(self.layers):
            raise RuntimeError("Not every weight layer has captured integer codes")
        for name, layer in self.layers.items():
            weight = layer.module.weight.detach().cpu()
            high = layer.quantizer.high_bits_length
            if layer.quantizer.bits < 16 and layer.rotation_per_head is not None:
                weight = weight.reshape(weight.shape[0], layer.num_heads, layer.head_dim)
                weight = weight[..., : layer.head_dim - high].reshape(weight.shape[0], -1)
                layout = "per_head_low_concatenated"
            elif layer.quantizer.bits < 16 and layer.rotation is not None:
                weight = weight[:, : weight.shape[1] - high]
                layout = "contiguous_low"
            else:
                layout = "full"
            spec = self.specs[name]
            scales = self.tensors[name + ".scales"].repeat_interleave(spec["group_size"], dim=1)[:, : weight.shape[1]]
            codes = unpack_int4(self.tensors[name + ".codes"], weight.shape[1])
            if not torch.equal((codes.float() * scales).to(weight.dtype), weight):
                raise RuntimeError(f"Packed weights do not reconstruct the calibrated weight: {name}")
            spec["layout"] = layout

    def save(self, directory):
        from safetensors.torch import save_file

        self.validate()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        save_file(self.tensors, str(directory / "codes.safetensors"))
        (directory / "codes.json").write_text(
            json.dumps(
                {
                    "format_version": 1,
                    "purpose": "exact GPTQ codes for runtime feasibility tests",
                    "native_int4_execution": False,
                    "layers": self.specs,
                },
                indent=2,
            )
            + "\n"
        )
