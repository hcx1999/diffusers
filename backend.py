"""MPS DDIM, real packed W4A16, causal fixed-budget policy gradient."""
import torch as t, time, random, json, csv, statistics as st, argparse
from pathlib import Path
from torch import nn
from diffusers import UNet2DModel, DDIMScheduler

t.set_num_threads(1)

model = "google/ddpm-cat-256"
m = (
    UNet2DModel.from_pretrained(model, local_files_only=True, use_safetensors=True)
    .eval()
    .half()
    .to("mps")
)
s = DDIMScheduler.from_pretrained(model, local_files_only=True)

ops = t.ops.aten
high = True
calls = 0
num = 0
total = sum(l.numel() for l in m.parameters())
layers = []


@t.no_grad()
def convert(layer):
    global num
    w = (
        (
            layer.weight.permute(0, 2, 3, 1)
            if isinstance(layer, nn.Conv2d)
            else layer.weight
        )
        .flatten(1)
        .float()
    )
    n, k = w.shape
    num += w.numel()
    w = w.view(n, -1, 64)
    scale = w.abs().amax(-1).clamp_min(1e-6) / 7
    q = ((w / scale[:, :, None]).round() + 8).byte().reshape(n, k)
    packed = ops._convert_weight_to_int4pack((q[:, ::2] << 4) | q[:, 1::2], 2)
    sz = t.stack([scale, scale * 0], -1).transpose(0, 1).contiguous().half()
    original = layer.forward
    b = layer.bias

    def forward(x):
        global calls
        if high:
            return original(x)
        calls += 1
        if isinstance(layer, nn.Conv2d):
            y = (
                nn.functional.pad(x.permute(0, 2, 3, 1), (0, 0, 1, 1, 1, 1))
                .unfold(1, 3, 1)
                .unfold(2, 3, 1)
                .permute(0, 1, 2, 4, 5, 3)
                .reshape(-1, k)
                .contiguous()
            )
        else:
            y = x.reshape(-1, k).contiguous()
        z = ops._weight_int4pack_mm(y, packed, 64, sz)
        if b is not None:
            z = z + b
        if isinstance(layer, nn.Conv2d):
            return z.T.reshape(1, n, *x.shape[-2:])
        return z.view(*x.shape[:-1], n)

    layer.forward = forward


def setup(scope):
    if layers:
        raise RuntimeError("Start a new process to change scope")
    for name, l in m.named_modules():
        if (
            isinstance(l, nn.Linear)
            or (
                scope == "fast"
                and name.startswith(
                    ("mid_block.", "down_blocks.5.", "up_blocks.0.resnets.")
                )
                and isinstance(l, nn.Conv2d)
                and l.kernel_size == (3, 3)
                and l.in_channels >= 512
            )
        ) or (
            scope == "deep"
            and isinstance(l, nn.Conv2d)
            and l.kernel_size == (3, 3)
            and l.stride == (1, 1)
            and l.in_channels >= 512
        ):
            convert(l)
            layers.append(name)
