import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def quantize_activation(x, bits, group_size, high_channels, symmetric=False):
    if bits == 16:
        return x
    low_channels = x.shape[-1] - high_channels
    low, high = x[..., :low_channels], x[..., low_channels:]
    shape = low.shape
    if group_size > 0:
        low = F.pad(low, (0, (-low_channels) % group_size))
        low = low.reshape(*shape[:-1], -1, group_size)
    minimum = low.amin(-1, keepdim=True)
    maximum = low.amax(-1, keepdim=True)
    if group_size <= 0:
        minimum = minimum.clamp(max=0)
        maximum = maximum.clamp(min=0)
    if symmetric:
        bound = 2 ** (bits - 1) - 1
        scale = torch.maximum(minimum.abs(), maximum.abs()) / bound
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        low = (low / scale).round().clamp(-bound - 1, bound) * scale
    else:
        empty = (minimum == 0) & (maximum == 0)
        minimum = torch.where(empty, -torch.ones_like(minimum), minimum)
        maximum = torch.where(empty, torch.ones_like(maximum), maximum)
        scale = (maximum - minimum).clamp(min=1e-5) / (2**bits - 1)
        zero = (-minimum / scale).round()
        low = ((low / scale).round() + zero).clamp(0, 2**bits - 1)
        low = scale * (low - zero)
    low = low.reshape(*shape[:-1], -1)[..., :low_channels]
    return torch.cat((low, high), dim=-1)


class DiRotQLinear(nn.Module):
    """Reference-quality runtime with dequantized weights and floating-point GEMM."""

    def __init__(self, linear, rotation=None, *, bits=4, group_size=64, high_channels=0, symmetric=False):
        super().__init__()
        if bits not in (4, 8, 16):
            raise ValueError("Supported activation bit widths: 4, 8, 16")
        if rotation is not None:
            if rotation.ndim == 2 and rotation.shape != (linear.in_features, linear.in_features):
                raise ValueError("Dense rotation does not match the linear input")
            if rotation.ndim == 3 and rotation.shape[0] * rotation.shape[1] != linear.in_features:
                raise ValueError("Head rotation does not match the linear input")
            if rotation.ndim not in (2, 3) or rotation.shape[-1] != rotation.shape[-2]:
                raise ValueError("Expected square dense or per-head rotations")
        width = rotation.shape[-1] if rotation is not None else linear.in_features
        if bits != 16 and not 0 <= high_channels < width:
            raise ValueError("High-precision channels must leave a nonempty low-bit region")
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.weight = nn.Parameter(linear.weight.detach().clone(), requires_grad=False)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        self.register_buffer("rotation", None if rotation is None else rotation.detach().to(linear.weight).clone())
        self.bits, self.group_size = bits, group_size
        self.high_channels, self.symmetric = high_channels, symmetric

    def forward(self, x):
        if self.bits < 16:
            if self.rotation is None:
                x = quantize_activation(x, self.bits, self.group_size, self.high_channels, self.symmetric)
            elif self.rotation.ndim == 2:
                shape = x.shape
                x = (x.reshape(-1, shape[-1]) @ self.rotation).reshape(shape)
                x = quantize_activation(x, self.bits, self.group_size, self.high_channels, self.symmetric)
            else:
                heads, width, _ = self.rotation.shape
                leading = x.shape[:-1]
                rotated = torch.einsum("...hd,hde->...he", x.reshape(*leading, heads, width), self.rotation)
                low_width = width - self.high_channels
                if self.high_channels:
                    ordered = torch.cat(
                        (
                            rotated[..., :low_width].reshape(*leading, heads * low_width),
                            rotated[..., low_width:].reshape(*leading, heads * self.high_channels),
                        ),
                        dim=-1,
                    )
                    quantized = quantize_activation(
                        ordered, self.bits, low_width, heads * self.high_channels, self.symmetric
                    )
                    low = quantized[..., : heads * low_width].reshape(*leading, heads, low_width)
                    high = quantized[..., heads * low_width :].reshape(*leading, heads, self.high_channels)
                    x = torch.cat((low, high), dim=-1).reshape(*leading, self.in_features)
                else:
                    x = quantize_activation(
                        rotated.reshape(*leading, self.in_features), self.bits, self.group_size, 0, self.symmetric
                    )
        return F.linear(x, self.weight, self.bias)

    def specification(self):
        heads = self.rotation.shape[0] if self.rotation is not None and self.rotation.ndim == 3 else 1
        return {
            "in_features": self.in_features,
            "out_features": self.out_features,
            "bias": self.bias is not None,
            "bits": self.bits,
            "group_size": self.group_size,
            "high_channels": self.high_channels,
            "symmetric": self.symmetric,
            "rotation_shape": None if self.rotation is None else list(self.rotation.shape),
            "actual_high_activation_fraction": 1.0
            if self.bits == 16
            else heads * self.high_channels / self.in_features,
            "dtype": str(self.weight.dtype).removeprefix("torch."),
        }


def replace_module(model, name, replacement):
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child, replacement)


def nonpersistent_buffers(model):
    return {
        f"{name}.{key}" if name else key: module._buffers[key]
        for name, module in model.named_modules()
        for key in module._non_persistent_buffers_set
        if module._buffers[key] is not None
    }


def save_transformer(model, directory, provenance):
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    specs = {
        name: module.specification() for name, module in model.named_modules() if isinstance(module, DiRotQLinear)
    }
    if not specs:
        raise ValueError("Transformer contains no DiRotQ layers")
    buffers = nonpersistent_buffers(model)
    manifest = {
        "format_version": 2,
        "runtime": "reference_fake_quant",
        "packed_low_bit": False,
        "model_class": type(model).__name__,
        "layers": specs,
        "nonpersistent_buffers": sorted(buffers),
        "provenance": provenance,
    }
    model.save_config(directory)
    save_file(
        {name: value.detach().cpu().contiguous().clone() for name, value in model.state_dict().items()},
        str(directory / "model.safetensors"),
    )
    if buffers:
        save_file(
            {name: value.detach().cpu().contiguous().clone() for name, value in buffers.items()},
            str(directory / "nonpersistent_buffers.safetensors"),
        )
    (directory / "dirotq.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_transformer(directory, device="cpu"):
    from safetensors.torch import load_file

    from diffusers import PixArtTransformer2DModel

    directory = Path(directory)
    manifest = json.loads((directory / "dirotq.json").read_text())
    if (manifest["format_version"], manifest["runtime"], manifest["model_class"]) != (
        2,
        "reference_fake_quant",
        "PixArtTransformer2DModel",
    ):
        raise ValueError("Unsupported DiRotQ checkpoint format or architecture")
    state = load_file(str(directory / "model.safetensors"))
    # Construct buffer shapes before restoring their saved values and dtypes.
    with torch.device("cpu"):
        model = PixArtTransformer2DModel.from_config(PixArtTransformer2DModel.load_config(directory))
        for name, spec in manifest["layers"].items():
            old = model.get_submodule(name)
            if not isinstance(old, nn.Linear) or old.weight.shape != (spec["out_features"], spec["in_features"]):
                raise ValueError(f"Layer shape mismatch: {name}")
            linear = nn.Linear(
                spec["in_features"], spec["out_features"], bias=spec["bias"], dtype=getattr(torch, spec["dtype"])
            )
            rotation = (
                None
                if spec["rotation_shape"] is None
                else torch.empty(spec["rotation_shape"], dtype=linear.weight.dtype)
            )
            replace_module(
                model,
                name,
                DiRotQLinear(
                    linear,
                    rotation,
                    bits=spec["bits"],
                    group_size=spec["group_size"],
                    high_channels=spec["high_channels"],
                    symmetric=spec["symmetric"],
                ),
            )
    model.load_state_dict(state, strict=True, assign=True)
    expected_buffers = nonpersistent_buffers(model)
    if set(manifest["nonpersistent_buffers"]) != set(expected_buffers):
        raise ValueError("Nonpersistent buffer manifest does not match the model")
    if expected_buffers:
        buffers = load_file(str(directory / "nonpersistent_buffers.safetensors"))
        if set(buffers) != set(expected_buffers):
            raise ValueError("Nonpersistent buffer checkpoint is incomplete")
        for name, value in buffers.items():
            if value.shape != expected_buffers[name].shape:
                raise ValueError(f"Nonpersistent buffer shape mismatch: {name}")
            parent_name, _, key = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, key, value)
    return model.eval().requires_grad_(False).to(device)
