from types import SimpleNamespace

import pytest
import torch
from dirotq_plugin.parallel import ParallelDenoiser, _inputs, _StoredAttention
from torch import nn


def test_split_matches_cfg_order():
    values = tuple(torch.arange(6).reshape(2, 3) + i for i in range(4))
    for i in range(2):
        for source, part in zip(values, _inputs(*values, i), strict=True):
            torch.testing.assert_close(part, source[i : i + 1])
    with pytest.raises(ValueError, match="CFG"):
        _inputs(values[0][:1], *values[1:], 0)


def test_reuse_and_refresh():
    stored = _StoredAttention(nn.Identity())
    first = stored(torch.zeros(1))
    stored.reuse = True
    assert stored(torch.ones(1)).item() == 0
    stored.reuse = False
    assert stored(torch.ones(1)) is first
    assert first.item() == 1


def test_setup_guards():
    pipe = SimpleNamespace(transformer=nn.Linear(2, 2).eval())
    with pytest.raises(ValueError, match="different GPUs"):
        ParallelDenoiser([pipe, pipe])
    with pytest.raises(ValueError, match="positive"):
        ParallelDenoiser([pipe], graph=True, reuse_steps=(0,))
    with pytest.raises(ValueError, match="evaluation"):
        pipe.transformer.train()
        ParallelDenoiser([pipe])
