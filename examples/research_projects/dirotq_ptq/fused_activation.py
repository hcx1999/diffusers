import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _half(value):
    return value.to(tl.float16).to(tl.float32)


@triton.jit
def _quantize_pack(
    X,
    PACKED,
    SCALES,
    CORRECTION,
    M: tl.constexpr,
    G: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE_M: tl.constexpr,
    STRIDE_G: tl.constexpr,
    STRIDE_K: tl.constexpr,
    GPAD: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    group = tl.program_id(1)
    columns = tl.arange(0, 64)
    valid = (rows[:, None] < M) & (group < G) & (columns[None, :] < WIDTH)
    values = tl.load(X + rows[:, None] * STRIDE_M + group * STRIDE_G + columns[None, :] * STRIDE_K, valid, 0).to(
        tl.float32
    )
    minimum = tl.min(tl.where(columns[None, :] < WIDTH, values, float("inf")), axis=1)
    maximum = tl.max(tl.where(columns[None, :] < WIDTH, values, float("-inf")), axis=1)
    empty = (minimum == 0) & (maximum == 0)
    minimum = tl.where(empty, -1.0, minimum)
    maximum = tl.where(empty, 1.0, maximum)
    difference = tl.maximum(_half(maximum - minimum), tl.full((), 1e-5, tl.float16).to(tl.float32))
    scale = _half(tl.div_rn(difference, 15.0))
    zero = libdevice.nearbyint(_half(tl.div_rn(-minimum, scale)))
    rounded = libdevice.nearbyint(_half(tl.div_rn(values, scale[:, None])))
    unsigned = tl.minimum(tl.maximum(_half(rounded + zero[:, None]), 0.0), 15.0)
    codes = tl.where(valid, unsigned - 8.0, 0.0).to(tl.int32)
    packed = tl.sum((codes.reshape(ROWS, 8, 8).to(tl.uint32) & 15) << (tl.arange(0, 8)[None, None, :] * 4), axis=2)
    words = tl.arange(0, 8)
    block_row = rows // 256
    warp = rows % 256 // 32
    tile = rows % 32 // 16
    half_row = rows % 16 // 8
    lane = (rows % 8)[:, None] * 4 + words[None, :] % 4
    register = words[None, :] // 4 * 2 + half_row[:, None]
    offsets = (
        (((block_row[:, None] * GPAD + group) * 8 + warp[:, None]) * 2 + tile[:, None]) * 32 + lane
    ) * 4 + register
    tl.store(PACKED + offsets, packed)
    scale_offsets = (block_row * GPAD + group) * 256 + warp * 32 + tile * 16 + rows % 8 * 2 + half_row
    tl.store(SCALES + scale_offsets, tl.where((rows < M) & (group < G), scale, 1.0))
    correction = _half(_half(8.0 - zero) * scale)
    tl.store(CORRECTION + rows * G + group, correction, (rows < M) & (group < G))


def quantize_pack(low):
    if low.dtype != torch.float16 or low.ndim != 3 or low.shape[-1] not in (63, 64):
        raise ValueError("The fused probe supports FP16 groups of 63 or 64 channels")
    rows, groups, width = low.shape
    padded_rows = triton.cdiv(rows, 256) * 256
    padded_groups = triton.cdiv(groups, 2) * 2
    packed = torch.empty(padded_rows, padded_groups * 8, dtype=torch.int32, device=low.device)
    scales = torch.empty(padded_groups, padded_rows, dtype=torch.float16, device=low.device)
    correction = torch.empty(rows, groups, dtype=torch.float16, device=low.device)
    _quantize_pack[(padded_rows // 16, padded_groups)](
        low,
        packed,
        scales,
        correction,
        rows,
        groups,
        width,
        *low.stride(),
        padded_groups,
        16,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return packed.view(torch.int8).reshape(padded_rows, padded_groups * 32), scales, correction
