import hashlib
import json
import weakref
from contextlib import contextmanager

import torch
from safetensors import safe_open


FORMAT = "pixart-sigma-ffn-w4a4-v1"


def validate_layers(indices):
    if not isinstance(indices, list) or not indices or any(type(i) is not int or not 0 <= i < 28 for i in indices):
        raise ValueError("Expected PixArt down-projection indices in [0, 27]")
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate down-projection indices")
    return tuple(sorted(indices))


def ffn_digest(blocks):
    digest = hashlib.sha256()
    for block in blocks:
        for tensor in block.ff.parameters():
            digest.update(tensor.detach().contiguous().cpu().numpy())
    return digest.hexdigest()


_UP = {
    "order": ((1152,), torch.int32),
    "rotation": ((64, 64), torch.float16),
    "weight": ((4608, 512), torch.int8),
    "scales": ((16, 4608), torch.float16),
    "residual": ((4608, 208), torch.float16),
    "bias": ((4608,), torch.float16),
}
_DOWN = {
    "down_weight": ((1152, 2304), torch.int8),
    "down_scales": ((72, 1152), torch.float16),
    "down_bias": ((1152,), torch.float16),
}


def _read_layer(source, index, packed_down, device):
    tensors = {}
    for name, (shape, dtype) in (_UP | _DOWN if packed_down else _UP).items():
        value = source.get_tensor(f"{index}.{name}")
        if value.shape != shape or value.dtype != dtype:
            raise ValueError(f"Invalid layout for layer {index} tensor {name}")
        if name == "order" and not torch.equal(value.sort().values, torch.arange(1152)):
            raise ValueError(f"Invalid channel permutation for layer {index}")
        tensors[name] = value.to(device)
    return tensors


def _prepare(blocks, checkpoint):
    if len(blocks) != 28:
        raise ValueError("Expected 28 PixArt-Sigma transformer blocks")
    device = next(blocks[0].ff.parameters()).device
    if device.type != "cuda" or device != torch.device("cuda", torch.cuda.current_device()):
        raise ValueError("Load the pipeline on the current CUDA device before enabling INT4")
    if any(p.device != device or p.dtype != torch.float16 for b in blocks for p in b.ff.parameters()):
        raise ValueError("Expected all FFNs on one GPU in FP16")
    if any(b.ff.training or b.ff.net[0].approximate != "tanh" for b in blocks):
        raise ValueError("Expected evaluation-mode PixArt FFNs with tanh GELU")

    from ._cuda import PackedFFN

    with safe_open(checkpoint, framework="pt", device="cpu") as source:
        meta = source.metadata() or {}
        if meta.get("format") != FORMAT or meta.get("ffn_sha256") != ffn_digest(blocks):
            raise ValueError("Checkpoint format or base FFN weights do not match")
        selected = validate_layers(json.loads(meta["down_layers"]))
        replacements = []
        for index, block in enumerate(blocks):
            tensors = _read_layer(source, index, index in selected, device)
            down = None if index in selected else block.ff.net[2]
            replacements.append(PackedFFN(tensors, down).eval())
    return replacements, selected


def _inactive_model(pipe):
    model = pipe.transformer
    if getattr(model, "_dirotq_deployed", False):
        raise RuntimeError("The deployed pipeline has no FP16 backup. Reload the base model.")
    if hasattr(model, "_dirotq_originals"):
        raise RuntimeError("DiRotQ is already enabled. Call restore(pipe) first.")
    return model


def _signature(blocks):
    return tuple(
        (id(block.ff), id(p), p.data_ptr(), p.device, p.dtype, p._version)
        for block in blocks
        for p in block.ff.parameters()
    )


class PreparedPlugin:
    """Keep a validated adapter on one GPU for repeated use with an unchanged model."""

    def __init__(self, pipe, checkpoint):
        model = _inactive_model(pipe)
        blocks = model.transformer_blocks
        if any(p.is_inference() for b in blocks for p in b.ff.parameters()):
            raise ValueError("Prepared adapters require tensors with version counters")
        self._model = weakref.ref(model)
        self._signature = _signature(blocks)
        self._layers, self.selected = _prepare(blocks, checkpoint)

    def _resolve(self, model):
        blocks = model.transformer_blocks
        if model is not self._model() or any(b.ff.training for b in blocks) or self._signature != _signature(blocks):
            raise ValueError("The base model changed. Prepare a new plugin.")
        return self._layers, self.selected


def quantize(pipe, checkpoint):
    """Install a checkpoint or a PreparedPlugin and return its INT4 down-projection indices."""
    model = _inactive_model(pipe)
    blocks = model.transformer_blocks
    if isinstance(checkpoint, PreparedPlugin):
        replacements, selected = checkpoint._resolve(model)
    else:
        replacements, selected = _prepare(blocks, checkpoint)
    model._dirotq_originals = tuple(block.ff for block in blocks)
    try:
        for block, replacement in zip(blocks, replacements, strict=True):
            block.ff = replacement
    except BaseException:
        restore(pipe)
        raise
    return selected


def deploy(pipe, checkpoint):
    """Release the FP16 backup after activation. Reload the base pipeline to return to FP16."""
    selected = quantize(pipe, checkpoint)
    model = pipe.transformer
    model._dirotq_deployed = True
    del model._dirotq_originals
    return selected


def restore(pipe):
    """Put the original FFNs back in place. Calling twice is safe."""
    model = pipe.transformer
    if getattr(model, "_dirotq_deployed", False):
        raise RuntimeError("The deployed pipeline has no FP16 backup. Reload the base model.")
    if hasattr(model, "_dirotq_originals"):
        for block, original in zip(model.transformer_blocks, model._dirotq_originals, strict=True):
            block.ff = original
        del model._dirotq_originals


@contextmanager
def quantized(pipe, checkpoint):
    """Enable INT4 for a single scope and restore the original FFNs on exit."""
    layers = quantize(pipe, checkpoint)
    try:
        yield layers
    finally:
        restore(pipe)
