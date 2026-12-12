from types import SimpleNamespace

import pytest
import torch
from dirotq_plugin import pixart, quantize, quantized, restore
from torch import nn


def dummy_pipeline():
    model = nn.Module()
    model.transformer_blocks = nn.ModuleList([nn.Module(), nn.Module()])
    for block in model.transformer_blocks:
        block.ff = nn.Linear(2, 2)
    return SimpleNamespace(transformer=model)


def test_switch_and_restore(monkeypatch):
    pipe = dummy_pipeline()
    blocks = pipe.transformer.transformer_blocks
    originals = [b.ff for b in blocks]
    replacements = [nn.Identity(), nn.Identity()]
    monkeypatch.setattr(pixart, "_prepare", lambda *_: (replacements, (1,)))
    assert quantize(pipe, "auto") == (1,)
    assert [b.ff for b in blocks] == replacements
    with pytest.raises(RuntimeError, match="already enabled"):
        quantize(pipe, "auto")
    restore(pipe)
    restore(pipe)
    assert [b.ff for b in blocks] == originals
    with pytest.raises(RuntimeError, match="generation failed"), quantized(pipe, "auto") as selected:
        assert selected == (1,)
        assert [b.ff for b in blocks] == replacements
        raise RuntimeError("generation failed")
    assert [b.ff for b in blocks] == originals


def test_failed_install_is_atomic(monkeypatch):
    pipe = dummy_pipeline()
    blocks = pipe.transformer.transformer_blocks
    originals = [b.ff for b in blocks]
    with pytest.raises(ValueError, match="28 PixArt"):
        quantize(pipe, "auto")
    monkeypatch.setattr(pixart, "_prepare", lambda *_: ([nn.Identity(), object()], (1,)))
    with pytest.raises(TypeError):
        quantize(pipe, "auto")
    assert [b.ff for b in blocks] == originals
    assert not hasattr(pipe.transformer, "_dirotq_originals")


@pytest.mark.parametrize("indices", [[], [1, 1], [True], [28], [-1], "3"])
def test_invalid_layers(indices):
    with pytest.raises(ValueError):
        pixart.validate_layers(indices)


def test_reject_out_of_bounds_kernel_indices():
    source = SimpleNamespace(get_tensor=lambda name: torch.arange(1, 1153, dtype=torch.int32))
    with pytest.raises(ValueError, match="permutation"):
        pixart._read_layer(source, 0, False, "cpu")


def test_reuse_rejects_changed_weights(monkeypatch):
    from dirotq_plugin import PreparedPlugin

    pipe = dummy_pipeline()
    pipe.transformer.eval()
    calls = []

    def prepare(blocks, checkpoint):
        calls.append(checkpoint)
        return [nn.Identity() for _ in blocks], (1,)

    monkeypatch.setattr(pixart, "_prepare", prepare)
    adapter = PreparedPlugin(pipe, "auto")
    for _ in range(3):
        with quantized(pipe, adapter):
            assert isinstance(pipe.transformer.transformer_blocks[0].ff, nn.Identity)
    assert calls == ["auto"]
    with pytest.raises(ValueError, match="changed"):
        quantize(dummy_pipeline(), adapter)
    with torch.no_grad():
        pipe.transformer.transformer_blocks[0].ff.weight.add_(1)
    with pytest.raises(ValueError, match="changed"):
        quantize(pipe, adapter)


def test_deployment_drops_backup(monkeypatch):
    import weakref

    from dirotq_plugin import deploy

    pipe = dummy_pipeline()
    original = weakref.ref(pipe.transformer.transformer_blocks[0].ff)
    monkeypatch.setattr(pixart, "_prepare", lambda *_: ([nn.Identity(), nn.Identity()], (1,)))
    deploy(pipe, "auto")
    assert original() is None
    with pytest.raises(RuntimeError, match="no FP16 backup"):
        restore(pipe)
    with pytest.raises(RuntimeError, match="no FP16 backup"):
        quantize(pipe, "auto")


@torch.no_grad()
def test_text_cache_tracks_input_and_cleans_up():
    from dirotq_plugin import cached_text

    pipe = dummy_pipeline()
    model = pipe.transformer
    model.caption_projection = nn.Linear(2, 2)
    for block in model.transformer_blocks:
        block.attn2 = nn.Module()
        block.attn2.to_kv = nn.Linear(2, 4)
    model.eval()
    original = model.caption_projection
    x = torch.zeros(1, 2)
    with pytest.raises(RuntimeError, match="exit"), cached_text(pipe) as cache:
        for _ in range(2):
            y = model.caption_projection(x).view(1, 1, 2)
            for block in model.transformer_blocks:
                block.attn2.to_kv(y)
        assert [m.hits for m in cache] == [1, 1, 1]
        x.add_(1)
        torch.testing.assert_close(model.caption_projection(x), original(x))
        assert cache[0].hits == 1
        raise RuntimeError("exit")
    assert model.caption_projection is original
    assert all(m.last is None for m in cache)
