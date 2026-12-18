import math
from contextlib import contextmanager
from numbers import Real

from diffusers.hooks import FirstBlockCacheConfig, apply_first_block_cache
from diffusers.hooks.first_block_cache import _FBC_BLOCK_HOOK, _FBC_LEADER_BLOCK_HOOK, FBCBlockHook
from diffusers.hooks.hooks import HookRegistry
from diffusers.models.cache_utils import CacheMixin
from diffusers.models.transformers.transformer_sd3 import SD3Transformer2DModel


class _SD3FBCTailHook(FBCBlockHook):
    def __init__(self, state_manager):
        super().__init__(state_manager, is_tail=True)

    def new_forward(self, module, *args, **kwargs):
        state = self.state_manager.get_state()
        if state.should_compute:
            output = self.fn_ref.original_forward(*args, **kwargs)
            if not isinstance(output, tuple) or len(output) != 2 or output[0] is not None:
                raise RuntimeError("SD3 FBC tail requires a (None, hidden_states) output")
            image_residual = output[1] - state.head_block_output[0]
            state.tail_block_residuals = (image_residual, 0)
            return output
        hidden_states = self._metadata._get_parameter_from_args_kwargs("hidden_states", args, kwargs)
        return None, hidden_states


@contextmanager
def sd3_first_block_cache(transformer, threshold):
    if not isinstance(threshold, Real) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be a finite nonnegative real number")
    if not isinstance(transformer, SD3Transformer2DModel):
        raise ValueError("SD3 FirstBlockCache requires SD3Transformer2DModel")
    blocks = list(transformer.transformer_blocks)
    if len(blocks) < 2 or not blocks[-1].context_pre_only or any(block.context_pre_only for block in blocks[:-1]):
        raise ValueError("SD3 FBC requires at least two blocks and a single context-pre-only tail")
    for module in transformer.modules():
        registry = getattr(module, "_diffusers_hook", None)
        if registry is not None and any(
            name in (_FBC_BLOCK_HOOK, _FBC_LEADER_BLOCK_HOOK) or hook._is_stateful
            for name, hook in registry.hooks.items()
        ):
            raise ValueError("An active stateful cache hook already exists on this transformer")

    missing = object()
    originals = [
        (module, module.__dict__.get("forward", missing), module.__dict__.get("_diffusers_hook", missing))
        for module in (transformer, *blocks)
    ]
    state_manager = None
    try:
        apply_first_block_cache(transformer, FirstBlockCacheConfig(threshold=float(threshold)))
        tail_registry = blocks[-1]._diffusers_hook
        state_manager = tail_registry.get_hook(_FBC_BLOCK_HOOK).state_manager
        tail_registry.remove_hook(_FBC_BLOCK_HOOK, recurse=False)
        tail_registry.register_hook(_SD3FBCTailHook(state_manager), _FBC_BLOCK_HOOK)
        root_registry = HookRegistry.check_if_exists_or_initialize(transformer)
        root_registry.invalidate_child_registries_cache()
        with CacheMixin.cache_context(transformer, "cond"):
            yield transformer
    finally:
        if state_manager is not None:
            state_manager.reset()
        for module, forward, original_registry in reversed(originals):
            registry = getattr(module, "_diffusers_hook", None)
            if registry is not None:
                registry.remove_hook(_FBC_BLOCK_HOOK, recurse=False)
                registry.remove_hook(_FBC_LEADER_BLOCK_HOOK, recurse=False)
                registry.invalidate_child_registries_cache()
                if original_registry is missing and not registry.hooks:
                    delattr(module, "_diffusers_hook")
            if forward is missing:
                if "forward" in module.__dict__:
                    delattr(module, "forward")
            else:
                module.forward = forward
