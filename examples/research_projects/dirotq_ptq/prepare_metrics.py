import argparse
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download


CLIP_ID = "openai/clip-vit-large-patch14"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--staging", type=Path, required=True)
    args = parser.parse_args()
    snapshot_download(
        CLIP_ID,
        revision=CLIP_REVISION,
        local_dir=args.staging / "clip",
        max_workers=2,
        allow_patterns=["*.json", "merges.txt", "vocab.json", "model.safetensors"],
    )
    torch.hub.set_dir(str(args.staging / "torch"))
    from torchvision.models import AlexNet_Weights, alexnet

    alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
    for source in args.staging.rglob("*"):
        relative = source.relative_to(args.staging)
        if source.is_file() and ".cache" not in relative.parts:
            target = args.directory / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if source.stat().st_size != target.stat().st_size:
                raise IOError(f"Incomplete copy: {target}")
    (args.directory / "provenance.json").write_text(
        json.dumps(
            {
                "clip_model": CLIP_ID,
                "clip_revision": CLIP_REVISION,
                "lpips": "0.1.4",
                "lpips_network": "alex",
                "lpips_version": "0.1",
                "alexnet": "torchvision AlexNet_Weights.IMAGENET1K_V1",
            },
            indent=2,
        )
        + "\n"
    )
