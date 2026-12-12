"""Compare accelerated PixArt pipelines with matched prompts, seeds and generation settings."""

import argparse
import hashlib
import json
import os
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from dirotq_plugin import deploy, fast_pixart
from PIL import Image
from run_screening import generate, load_pipeline
from torch.nn import functional as F

from diffusers import PixArtTransformer2DModel


class SageProcessor:
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
        from sageattention import sageattn

        if attention_mask is not None or encoder_hidden_states is not None or attn.norm_q or attn.norm_k:
            raise ValueError("Expected plain PixArt self-attention")
        b, n, d = hidden_states.shape
        if d != 1152 or attn.heads != 16:
            raise ValueError("Expected 16 heads of 72 channels")
        qkv = attn.to_qkv(hidden_states).view(b, n, 3, 16, 72)
        q, k, v = F.pad(qkv, (0, 24)).unbind(2)
        y = sageattn(q, k, v, tensor_layout="NHD", sm_scale=72**-0.5)
        return attn.to_out[1](attn.to_out[0](y[..., :72].reshape(b, n, d)))


class Reuse(torch.nn.Module):
    def __init__(self, attention, steps):
        super().__init__()
        self.attention = attention
        self.steps = steps
        self.index = 0
        self.saved = None

    def forward(self, x, **kwargs):
        i = self.index
        self.index += 1
        if i not in self.steps:
            self.saved = self.attention(x, **kwargs)
        return self.saved


@contextmanager
def attention_mode(model, mode):
    with ExitStack() as stack:
        for block in model.transformer_blocks:
            if mode == "sage":
                stack.enter_context(patch.object(block.attn1, "processor", SageProcessor()))
            elif mode.startswith("skip"):
                steps = {"skip4": (6, 9, 12, 15), "skip7": (4, 6, 8, 10, 12, 14, 16)}[mode]
                stack.enter_context(patch.object(block, "attn1", Reuse(block.attn1, steps)))
        yield


def configure(pipe, cache, fp16):
    pipe.transformer.fuse_qkv_projections()
    pipe.transformer.eval().requires_grad_(False)
    if not fp16:
        deploy(pipe, cache / "auto20.safetensors")


def sync(devices):
    for device in range(devices):
        torch.cuda.synchronize(device)
    return time.perf_counter()


@torch.no_grad()
def main(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cache = args.cache
    modes = args.modes.split(",")
    dual = any(m.startswith("dual") for m in modes)
    pipe = load_pipeline(cache / "pixart_sigma")
    configure(pipe, cache, args.fp16)
    models = [pipe]
    if dual:
        with torch.cuda.device(1):
            remote = PixArtTransformer2DModel.from_pretrained(
                cache / "pixart_sigma/transformer", local_files_only=True, torch_dtype=torch.float16
            ).to("cuda:1")
            second = SimpleNamespace(transformer=remote)
            configure(second, cache, args.fp16)
            models.append(second)
    runners = {}
    available = {
        "dual": (),
        "graph": (),
        "dual_graph": (),
        "dual_graph4": (6, 9, 12, 15),
        "dual_graph7": (4, 6, 8, 10, 12, 14, 16),
        "graph7": (4, 6, 8, 10, 12, 14, 16),
    }
    if any(m in available for m in modes):
        from dirotq_plugin.parallel import ParallelDenoiser

        for m in modes:
            if m in available:
                runners[m] = ParallelDenoiser(models if m.startswith("dual") else [pipe], "graph" in m, available[m])
    settings = json.loads((cache / "parallel_500_v1/shard_0/result.json").read_text())["settings"]
    samples = json.loads((args.output / "samples.json").read_text())
    records = []
    report = {
        "status": "running",
        "precision": "fp16" if args.fp16 else "auto",
        "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
        "device": torch.cuda.get_device_name(),
        "settings": settings,
        "torch": torch.__version__,
        "records": records,
        "modes": modes,
    }
    dest = args.output / args.name
    dest.mkdir(exist_ok=False)

    def save():
        tmp = dest / "summary.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
        tmp.replace(dest / "summary.json")

    save()
    for index in range(-1, args.count):
        item = samples[index]
        offset = index % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            start = sync(len(models))
            with ExitStack() as stack:
                if mode in runners:
                    stack.enter_context(runners[mode].active())
                else:
                    if mode not in ("base", "skip4", "skip7", "sage"):
                        raise ValueError(mode)
                    stack.enter_context(attention_mode(pipe.transformer, mode))
                    stack.enter_context(fast_pixart(pipe))
                image = generate(pipe, item, settings)[0]
            seconds = sync(len(models)) - start
            if not torch.isfinite(image).all():
                raise ValueError("Nonfinite pixels")
            pixels = (image.permute(1, 2, 0).float().cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
            digest = hashlib.sha256(pixels.tobytes()).hexdigest()
            match = digest == item[report["precision"]]["sha256"]
            print(index, mode, round(seconds, 5), match, flush=True)
            if mode == "base" and not match:
                raise ValueError("Plugin baseline differs from the frozen run")
            if index >= 0:
                Image.fromarray(pixels).save(dest / f"{index}_{mode}.png", compress_level=1)
            records.append(
                {"index": index, "mode": mode, "id": item["id"], "seconds": seconds, "sha256": digest, "exact": match}
            )
            save()
    report["status"] = "complete"
    save()
    print("Done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("name")
    parser.add_argument("modes")
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--fp16", action="store_true")
    main(parser.parse_args())
