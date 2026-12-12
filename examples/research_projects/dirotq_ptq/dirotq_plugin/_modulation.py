"""Fuse PixArt scaling and addition, keeping the intermediate FP16 rounding."""

from contextlib import contextmanager

import torch
import triton
import triton.language as tl


@triton.jit
def _affine(X, G, Y, OUT, TOKENS: tl.constexpr, BROADCAST: tl.constexpr):
    row = tl.program_id(0)
    channel = tl.program_id(1) * 384 + tl.arange(0, 512)
    valid = channel < (tl.program_id(1) + 1) * 384
    pos = row * 1152 + channel
    param = (row // TOKENS) * 1152 + channel
    x = tl.load(X + pos, valid, 0.0)
    gain = tl.load(G + param, valid, 0.0)
    y = tl.load(Y + (param if BROADCAST else pos), valid, 0.0)
    product = (x.to(tl.float32) * gain.to(tl.float32)).to(tl.float16)
    tl.store(OUT + pos, product + y, valid)


def affine(x, gain, y):
    batch, tokens, width = x.shape
    if width != 1152 or gain.shape != (batch, 1, width) or y.shape not in (gain.shape, x.shape):
        raise ValueError("Unsupported PixArt modulation layout")
    if not x.is_cuda or any(t.device != x.device or t.dtype != torch.float16 for t in (x, gain, y)):
        raise ValueError("Expected CUDA FP16 tensors on one device")
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    _affine[(batch * tokens, 3)](
        x.contiguous(),
        gain.contiguous(),
        y.contiguous(),
        out,
        tokens,
        y.shape[1] == 1,
        enable_fp_fusion=False,
        num_warps=4,
    )
    return out


class _Block(torch.nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        timestep=None,
        cross_attention_kwargs=None,
        class_labels=None,
    ):
        b = self.block
        if torch.is_grad_enabled() or cross_attention_kwargs or class_labels is not None:
            raise ValueError("Only plain PixArt inference is supported")
        sh, sc, g, sh2, sc2, g2 = (b.scale_shift_table[None] + timestep.reshape(hidden_states.shape[0], 6, -1)).chunk(
            6, dim=1
        )
        x = affine(b.norm1(hidden_states), 1 + sc, sh)
        x = affine(b.attn1(x, attention_mask=attention_mask), g, hidden_states)
        x = x + b.attn2(x, encoder_hidden_states=encoder_hidden_states, attention_mask=encoder_attention_mask)
        y = affine(b.norm2(x), 1 + sc2, sh2)
        return affine(b.ff(y), g2, x)


@contextmanager
def fused_modulation(pipe):
    model = pipe.transformer
    original = model.transformer_blocks
    if any(
        b.training
        or b.norm_type != "ada_norm_single"
        or b.pos_embed is not None
        or b.only_cross_attention
        or b.attn2 is None
        or b._chunk_size is not None
        for b in original
    ):
        raise ValueError("Expected unchunked PixArt-Sigma blocks in evaluation mode")
    model.transformer_blocks = torch.nn.ModuleList([_Block(b) for b in original])
    try:
        yield
    finally:
        model.transformer_blocks = original
