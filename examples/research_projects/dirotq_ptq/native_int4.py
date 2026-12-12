import importlib.util
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def load_packer(reference):
    path = Path(reference) / "speedup/nunchaku_pack.py"
    spec = importlib.util.spec_from_file_location("dirotq_external_packer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NunchakuWeightPacker(bits=4, warp_n=128)


def pack_activation(codes, scales):
    rows, width = codes.shape
    if rows % 256 or width % 64:
        raise ValueError("Native activation packing requires padded rows and groups of 64")
    # The public Nunchaku kernel uses m16n8k64 fragments inside 256-row tiles.
    values = codes.to(torch.int32).reshape(rows // 256, 8, 2, 2, 8, width // 64, 2, 4, 8)
    values = values.permute(0, 5, 1, 2, 4, 7, 6, 3, 8).contiguous() & 15
    shifts = torch.arange(0, 32, 4, device=codes.device, dtype=torch.int32)
    packed = (values << shifts).sum(-1, dtype=torch.int32).view(torch.int8).reshape(rows, width // 2)
    packed_scales = scales.reshape(rows // 256, 8, 2, 2, 8, width // 64)
    packed_scales = packed_scales.permute(0, 5, 1, 2, 4, 3).contiguous().reshape(width // 64, rows)
    return packed, packed_scales


def gemm(activation, weight, activation_scales, weight_scales, rows, outputs):
    from nunchaku.ops.gemm import svdq_gemm_w4a4_cuda

    result = torch.empty(rows, outputs, dtype=weight_scales.dtype, device=weight.device)
    svdq_gemm_w4a4_cuda(
        activation,
        weight,
        out=result,
        ascales=activation_scales,
        wscales=weight_scales,
        lora_scales=[],
        act_unsigned=False,
        fp4=False,
    )
    return result


class PackedW4A4Probe(nn.Module):
    """Experimental single-layer adapter; no end-to-end speed or quality claim."""

    def __init__(self, layer, codes, scales, spec, packer, fused_activation=False):
        super().__init__()
        if layer.bits != 4 or layer.symmetric or layer.rotation is None:
            raise ValueError("This feasibility adapter requires the asymmetric rotated A4 preset")
        self.in_features, self.out_features = layer.in_features, layer.out_features
        self.fused_activation = fused_activation
        self.high = layer.high_channels
        self.per_head = layer.rotation.ndim == 3
        self.heads = layer.rotation.shape[0] if self.per_head else 1
        self.group = spec["group_size"]
        if self.group not in (63, 64):
            raise ValueError("Only the current PixArt preset has been checked")
        self.register_buffer("rotation", layer.rotation.detach().clone())
        self.register_buffer("bias", None if layer.bias is None else layer.bias.detach().clone())
        low = codes.shape[1]
        groups = scales.shape[1]
        code_groups = codes.reshape(self.out_features, groups, self.group).to(torch.int32)
        code_groups = F.pad(code_groups, (0, 64 - self.group))
        code_groups = F.pad(code_groups, (0, 0, 0, groups % 2))
        padded_scales = F.pad(scales.half(), (0, groups % 2), value=1)
        self.groups = groups
        self.padded_width = code_groups.shape[1] * 64
        self.register_buffer("qweight", packer.pack_weight(code_groups.flatten(1)))
        self.register_buffer("wscales", packer.pack_scale(padded_scales, group_size=64))
        self.register_buffer(
            "group_sums", (code_groups[:, :groups].sum(-1).float() * scales.half().float()).half().T.contiguous()
        )
        if self.per_head:
            tail = layer.weight.reshape(self.out_features, self.heads, -1)[..., -self.high :].reshape(
                self.out_features, -1
            )
        else:
            tail = layer.weight[:, low:]
        self.register_buffer("tail_weight", tail.detach().contiguous())

    def prepare(self, x):
        x = x.reshape(-1, self.in_features)
        rows = x.shape[0]
        if self.per_head:
            rotated = torch.einsum("mhd,hde->mhe", x.reshape(rows, self.heads, -1), self.rotation)
            low = rotated[..., : -self.high].reshape(rows, self.groups, self.group)
            high = rotated[..., -self.high :].reshape(rows, -1)
        else:
            rotated = x @ self.rotation
            low = rotated[:, : self.in_features - self.high].reshape(rows, self.groups, self.group)
            high = rotated[:, self.in_features - self.high :]
        if self.fused_activation:
            from fused_activation import quantize_pack

            activation, activation_scales, correction = quantize_pack(low)
            return activation, activation_scales, correction, high, rows
        minimum = low.amin(-1, keepdim=True)
        maximum = low.amax(-1, keepdim=True)
        empty = (minimum == 0) & (maximum == 0)
        minimum = torch.where(empty, -torch.ones_like(minimum), minimum)
        maximum = torch.where(empty, torch.ones_like(maximum), maximum)
        scales = (maximum - minimum).clamp(min=1e-5) / 15
        zero = (-minimum / scales).round()
        signed = ((low / scales).round() + zero).clamp(0, 15) - 8
        correction = ((8 - zero) * scales).squeeze(-1)
        signed = F.pad(signed, (0, 64 - self.group, 0, self.groups % 2)).flatten(1)
        padded_rows = (-rows) % 256
        signed = F.pad(signed, (0, 0, 0, padded_rows))
        scales = F.pad(scales.squeeze(-1), (0, self.groups % 2, 0, padded_rows), value=1)
        activation, activation_scales = pack_activation(signed, scales)
        return activation, activation_scales, correction, high, rows

    def forward(self, x):
        activation, scales, correction, high, rows = self.prepare(x)
        result = gemm(activation, self.qweight, scales, self.wscales, activation.shape[0], self.out_features)[:rows]
        result = result + correction @ self.group_sums
        result = result + F.linear(high, self.tail_weight, self.bias)
        return result.reshape(*x.shape[:-1], self.out_features)
