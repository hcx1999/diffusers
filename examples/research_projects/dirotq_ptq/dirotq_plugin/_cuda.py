"""Inference kernels for the frozen 1152-channel PixArt-Sigma FFN layout."""

import torch
import triton
import triton.language as tl
from nunchaku.ops.gemm import svdq_gemm_w4a4_cuda
from torch.nn import functional as F
from triton.language.extra.cuda import libdevice


@triton.jit
def _half(value):
    return value.to(tl.float16).to(tl.float32)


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


class PackedFFN(torch.nn.Module):
    def __init__(self, tensors, down):
        super().__init__()
        for name, value in tensors.items():
            self.register_buffer(name, value)
        self.down = down
        self.factors = [1.0] * 13
        if down is None:
            self.register_buffer("smooth", self.scales.new_ones(4608))

    def forward(self, x):
        rows = x.numel() // 1152
        if x.device != self.weight.device or x.dtype != torch.float16 or x.shape[-1] != 1152:
            raise ValueError("Expected PixArt FP16 inputs on the same CUDA device as the plugin")
        if not x.is_contiguous() or rows == 0 or rows % 256:
            raise ValueError("Expected contiguous inputs with a multiple of 256 rows")
        codes = x.new_empty((rows, 128), dtype=torch.int32)
        scales = x.new_empty((16, rows))
        residual = x.new_empty((rows, 208), dtype=torch.float32)
        _direct_pack[(rows // 32, 19)](
            x, self.order, self.rotation, codes, scales, residual, True, enable_fp_fusion=False, num_warps=4
        )
        if self.down is None:
            packed = x.new_empty((rows, 2304), dtype=torch.uint8)
            factors = x.new_empty((72, rows))
            output = {"qout": packed, "oscales": factors, "smooth_factor": self.smooth}
        else:
            hidden = x.new_empty((rows, 4608))
            output = {"out": hidden}
        svdq_gemm_w4a4_cuda(
            codes.view(torch.int8),
            self.weight,
            ascales=scales,
            wscales=self.scales,
            lora_act_in=residual,
            lora_up=self.residual,
            lora_scales=self.factors,
            bias=self.bias,
            **output,
        )
        if self.down is not None:
            return self.down(F.gelu(hidden.view(*x.shape[:-1], 4608), approximate="tanh"))
        result = x.new_empty((rows, 1152))
        svdq_gemm_w4a4_cuda(
            packed,
            self.down_weight,
            out=result,
            ascales=factors,
            wscales=self.down_scales,
            bias=self.down_bias,
            act_unsigned=True,
            lora_scales=[],
        )
        return result.view_as(x)
