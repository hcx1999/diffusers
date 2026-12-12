"""Fixed-shape PixArt-Sigma inference with optional two-GPU classifier-free guidance."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from .text_cache import fast_pixart


def _inputs(x, text, mask, timestep, branch):
    values = (x, text, mask, timestep)
    if any(not isinstance(v, torch.Tensor) or v.ndim == 0 or v.shape[0] != 2 for v in values):
        raise ValueError("Expected a single image with two CFG predictions")
    if branch is None:
        return values
    return tuple(v.narrow(0, branch, 1) for v in values)


class _StoredAttention(torch.nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attention = attention
        self.value = None
        self.reuse = False

    def forward(self, x, **kwargs):
        if not self.reuse:
            y = self.attention(x, **kwargs)
            if self.value is None:
                self.value = torch.empty_like(y)
            self.value.copy_(y)
        return self.value


class _Branch:
    def __init__(self, model, graph, reuse_steps):
        self.call = model.forward
        self.device = next(model.parameters()).device
        self.graph_enabled = graph
        self.reuse_steps = reuse_steps
        self.layers = [_StoredAttention(b.attn1) for b in model.transformer_blocks] if reuse_steps else []
        self.graphs = {}
        self.step = 0
        self.static = None
        self.fresh = True

    def _forward(self, values):
        x, text, mask, t = values
        return self.call(
            x,
            encoder_hidden_states=text,
            encoder_attention_mask=mask,
            timestep=t,
            added_cond_kwargs={"resolution": None, "aspect_ratio": None},
            return_dict=False,
        )[0]

    def run(self, values):
        with torch.cuda.device(self.device):
            if self.static is None:
                self.static = tuple(torch.empty(v.shape, dtype=v.dtype, device=self.device) for v in values)
            for i, (dst, src) in enumerate(zip(self.static, values, strict=True)):
                if dst.shape != src.shape or dst.dtype != src.dtype:
                    raise ValueError("Shape or dtype changed. Recreate the denoiser.")
                if self.fresh or i in (0, 3):
                    dst.copy_(src, non_blocking=True)
            self.fresh = False
            if not self.graph_enabled:
                return self._forward(self.static)
            reuse = self.step in self.reuse_steps
            self.step += 1
            if reuse not in self.graphs:
                for layer in self.layers:
                    layer.reuse = reuse
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._forward(self.static)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = self._forward(self.static)
                self.graphs[reuse] = graph, output
            graph, output = self.graphs[reuse]
            graph.replay()
            return output


class ParallelDenoiser:
    """Use one preloaded model per device. Keep prompts fixed during each pipeline call."""

    def __init__(self, pipes, graph=False, reuse_steps=()):
        if len(pipes) not in (1, 2):
            raise ValueError("Expected one or two PixArt pipelines")
        if reuse_steps and (not graph or any(type(step) is not int or step <= 0 for step in reuse_steps)):
            raise ValueError("Reuse needs a graph and positive step indices")
        if any(p.transformer.training for p in pipes):
            raise ValueError("Switch all denoisers to evaluation mode before graph capture")
        self.pipes = pipes
        self.branches = [_Branch(p.transformer, graph, tuple(reuse_steps)) for p in pipes]
        self.graph = graph
        self.busy = False
        if len(pipes) == 2 and self.branches[0].device == self.branches[1].device:
            raise ValueError("CFG replicas must be on different GPUs")

    def _predict(
        self, hidden_states, encoder_hidden_states, encoder_attention_mask, timestep, added_cond_kwargs, return_dict
    ):
        if torch.is_grad_enabled() or return_dict or any(v is not None for v in added_cond_kwargs.values()):
            raise ValueError("Expected the standard PixArt-Sigma inference loop")
        values = (hidden_states, encoder_hidden_states, encoder_attention_mask, timestep)
        if len(self.branches) == 1:
            return (self.branches[0].run(_inputs(*values, None)).clone(),)
        negative = self.branches[1].run(_inputs(*values, 0))
        positive = self.branches[0].run(_inputs(*values, 1))
        return (torch.cat((negative.to(positive.device, non_blocking=True), positive)),)

    @contextmanager
    def active(self):
        """Wrap one pipeline call. Graphs replay all text projections with refreshed inputs."""
        from ._modulation import fused_modulation

        if self.busy:
            raise RuntimeError("Concurrent use of this denoiser is unsupported")
        self.busy = True
        try:
            with ExitStack() as stack:
                for runner, pipe in zip(self.branches, self.pipes, strict=True):
                    runner.fresh = True
                    runner.step = 0
                    if runner.layers:
                        for block, layer in zip(pipe.transformer.transformer_blocks, runner.layers, strict=True):
                            stack.enter_context(patch.object(block, "attn1", layer))
                    stack.enter_context(fused_modulation(pipe) if self.graph else fast_pixart(pipe))
                stack.enter_context(patch.object(self.pipes[0].transformer, "forward", self._predict))
                yield
        finally:
            self.busy = False
