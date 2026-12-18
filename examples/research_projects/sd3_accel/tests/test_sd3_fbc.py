import math
import sys
from pathlib import Path

import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sd3_fbc import sd3_first_block_cache

from diffusers import SD3Transformer2DModel
from diffusers.hooks.hooks import HookRegistry, ModelHook


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        return SD3Transformer2DModel(
            sample_size=4,
            patch_size=2,
            in_channels=4,
            out_channels=4,
            num_layers=3,
            attention_head_dim=4,
            num_attention_heads=2,
            joint_attention_dim=8,
            caption_projection_dim=8,
            pooled_projection_dim=8,
            pos_embed_max_size=4,
        ).eval()


def inputs(seed, batch=2):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return {
        "hidden_states": torch.randn(batch, 4, 4, 4, generator=generator),
        "encoder_hidden_states": torch.randn(batch, 3, 8, generator=generator),
        "pooled_projections": torch.randn(batch, 8, generator=generator),
        "timestep": torch.full((batch,), 700.0),
        "return_dict": False,
    }


def hook_state(model):
    return {
        name: (module.__dict__.get("forward"), module.__dict__.get("_diffusers_hook"))
        for name, module in model.named_modules()
    }


def test_cache_miss_matches_unmodified_sd3_and_restores_hooks(model):
    first, second = inputs(1), inputs(2)
    before = hook_state(model)
    with torch.no_grad():
        expected = [model(**value)[0] for value in (first, second)]
        with sd3_first_block_cache(model, threshold=0.0):
            actual = [model(**value)[0] for value in (first, second)]
        for left, right in zip(actual, expected):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert hook_state(model) == before


@pytest.mark.parametrize("batch", [1, 2])
def test_hit_skips_full_blocks_reuses_image_residual_and_returns_no_text(model, batch):
    counts = [0, 0, 0]
    handles = []
    head_inputs, head_outputs, tail_outputs = [], [], []

    def count(index):
        def observe(module, args):
            counts[index] += 1

        return observe

    def capture_head_input(module, args, kwargs):
        head_inputs.append({key: value.clone() if torch.is_tensor(value) else value for key, value in kwargs.items()})

    for i, block in enumerate(model.transformer_blocks):
        handles.append(block.ff.register_forward_pre_hook(count(i)))
    handles.append(model.transformer_blocks[0].register_forward_pre_hook(capture_head_input, with_kwargs=True))
    handles.append(
        model.transformer_blocks[0].register_forward_hook(lambda module, args, output: head_outputs.append(output))
    )
    handles.append(
        model.transformer_blocks[-1].register_forward_hook(lambda module, args, output: tail_outputs.append(output))
    )
    before = hook_state(model)
    try:
        with torch.no_grad():
            with sd3_first_block_cache(model, threshold=1e6):
                for seed in (1, 2, 3):
                    output = model(**inputs(seed, batch))[0]
                    assert torch.isfinite(output).all()
                assert counts == [3, 1, 1]
                assert all(output[0] is None for output in tail_outputs)
            raw_second_head = model.transformer_blocks[0](**head_inputs[1])
            residual = tail_outputs[0][1] - head_outputs[0][1]
            torch.testing.assert_close(tail_outputs[1][1], raw_second_head[1] + residual, rtol=0, atol=0)
    finally:
        for handle in handles:
            handle.remove()
    assert hook_state(model) == before


def test_new_request_starts_with_full_computation_and_prompt_replay_is_identical(model):
    values = []
    calls = []
    handle = model.transformer_blocks[-1].ff.register_forward_pre_hook(lambda module, args: calls.append(1))
    try:
        with torch.no_grad():
            for seeds in ((1, 2), (3, 4), (1, 2)):
                before = len(calls)
                with sd3_first_block_cache(model, threshold=1e6):
                    values.append([model(**inputs(seed))[0] for seed in seeds])
                assert len(calls) == before + 1
        for left, right in zip(values[0], values[2]):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
    finally:
        handle.remove()


def test_exception_removes_hooks_and_preserves_existing_stateless_hook(model):
    registry = HookRegistry.check_if_exists_or_initialize(model.transformer_blocks[1])
    sentinel = ModelHook()
    registry.register_hook(sentinel, "sentinel")
    before = hook_state(model)
    with pytest.raises(RuntimeError, match="fixture abort"):
        with torch.no_grad(), sd3_first_block_cache(model, threshold=1e6):
            model(**inputs(1))
            raise RuntimeError("fixture abort")
    assert hook_state(model) == before
    assert registry.get_hook("sentinel") is sentinel
    with torch.no_grad():
        assert torch.isfinite(model(**inputs(2))[0]).all()


@pytest.mark.parametrize("threshold", [-0.1, math.inf, math.nan])
def test_invalid_threshold_does_not_modify_model(model, threshold):
    before = hook_state(model)
    with pytest.raises(ValueError, match="threshold"):
        with sd3_first_block_cache(model, threshold):
            pass
    assert hook_state(model) == before


def test_nested_cache_context_is_rejected_without_damaging_outer_cache(model):
    with torch.no_grad(), sd3_first_block_cache(model, 1e6):
        first = model(**inputs(1))[0]
        with pytest.raises(ValueError, match="active"):
            with sd3_first_block_cache(model, 0.05):
                pass
        again = model(**inputs(1))[0]
    torch.testing.assert_close(first, again, rtol=0, atol=0)


def test_fp16_hit_and_miss_preserve_dtype_and_restore_stock(model):
    model.to(dtype=torch.float16)
    first, second = (
        {key: value.half() if torch.is_tensor(value) else value for key, value in inputs(seed).items()}
        for seed in (1, 2)
    )
    before = hook_state(model)
    with torch.no_grad():
        expected = model(**first)[0]
        with sd3_first_block_cache(model, threshold=0.0):
            actual = model(**first)[0]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with sd3_first_block_cache(model, threshold=1e6):
            model(**first)
            hit = model(**second)[0]
            assert hit.dtype == torch.float16
            assert torch.isfinite(hit).all()
        torch.testing.assert_close(model(**first)[0], expected, rtol=0, atol=0)
    assert hook_state(model) == before
