"""Freeze a completed layer search into a PixArt FFN checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from dirotq_plugin.pixart import FORMAT, ffn_digest, validate_layers
from safetensors.torch import save_file
from screening_plan import fingerprint
from select_ff_layers import prepare

from diffusers import PixArtTransformer2DModel


@torch.no_grad()
def main(args):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    plan = json.loads((args.calibration.parent / "plan.json").read_text())
    search = json.loads(args.selection.read_text())
    if search["status"] != "complete" or search["plan_sha256"] != fingerprint(plan):
        raise ValueError("Expected a completed search for this calibration plan")
    for name, digest in search["source_sha256"].items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed experiment source: {name}")
    selected = validate_layers(search["selected"]["layers"])
    model = (
        PixArtTransformer2DModel.from_pretrained(
            args.model / "transformer", local_files_only=True, torch_dtype=torch.float16
        )
        .eval()
        .to("cuda")
    )
    model.fuse_qkv_projections()
    metadata = {
        "format": FORMAT,
        "model": plan["model_id"],
        "revision": plan["model_revision"],
        "selection_sha256": fingerprint(search),
        "ffn_sha256": ffn_digest(model.transformer_blocks),
        "down_layers": json.dumps(selected),
    }
    slots, _, _ = prepare(args, model, plan)
    tensors = {}
    for index, slot in enumerate(slots):
        ff = slot["both"]
        p = ff.up.projection
        if p.first.mode != "hadamard" or p.factors != [1.0] * 13:
            raise ValueError("Unsupported projection")
        values = {
            "order": p.first.order,
            "rotation": p.first.block,
            "weight": p.weight,
            "scales": p.scales,
            "residual": p.up,
            "bias": p.packed_bias,
        }
        if index in selected:
            values.update(down_weight=ff.weight, down_scales=ff.scales, down_bias=ff.bias)
        if index == selected[0]:
            print({key: (list(t.shape), str(t.dtype)) for key, t in values.items()}, flush=True)
        tensors.update({f"{index}.{key}": t.contiguous().cpu() for key, t in values.items()})
    save_file(tensors, args.output, metadata=metadata)
    print(args.output, args.output.stat().st_size, metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["calibration", "selection", "model", "teacher-cache", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path(__file__).parent / "work/DiRotQ")
    main(parser.parse_args())
