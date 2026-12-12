"""Experimental reuse of PixArt text projections within a generation."""

from contextlib import contextmanager

import torch


class _Projection(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.last = None
        self.hits = 0

    def forward(self, x):
        if torch.is_grad_enabled() or self.original.training or x.is_inference() or torch.is_autocast_enabled():
            self.last = None
            return self.original(x)
        # Keep the previous input alive so a new allocation cannot reuse its address.
        key = (x.data_ptr(), x.shape, x.stride(), x.device, x.dtype, x._version)
        if self.last is not None and self.last[0] == key:
            self.hits += 1
            return self.last[2]
        result = self.original(x)
        self.last = (key, x, result)
        return result


@contextmanager
def cached_text(pipe):
    """Cache caption and cross-attention projections for one frozen, fused PixArt pipeline call."""
    model = pipe.transformer
    targets = [(model, "caption_projection")] + [(b.attn2, "to_kv") for b in model.transformer_blocks]
    if any(not isinstance(getattr(m, name, None), torch.nn.Module) for m, name in targets):
        raise ValueError("Expected PixArt with fused QKV projections")
    wrappers = []
    try:
        for module, name in targets:
            original = getattr(module, name)
            if isinstance(original, _Projection):
                raise RuntimeError("Text caching is already enabled")
            wrapper = _Projection(original)
            setattr(module, name, wrapper)
            wrappers.append(wrapper)
        yield wrappers
    finally:
        for (module, name), wrapper in zip(targets, wrappers):
            setattr(module, name, wrapper.original)
            wrapper.last = None


@contextmanager
def fast_pixart(pipe):
    """Use fused modulation and cache text projections for one PixArt-Sigma call."""
    from ._modulation import fused_modulation

    with cached_text(pipe), fused_modulation(pipe):
        yield
