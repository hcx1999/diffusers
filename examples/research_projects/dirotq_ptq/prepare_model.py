import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download


MODEL_ID = "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS"
MODEL_REVISION = "e102b3591cc82e97071b8b4cb90d834d0c487207"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--staging", type=Path)
    args = parser.parse_args()
    staging = args.staging or args.directory
    snapshot_download(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_dir=staging,
        max_workers=2,
        allow_patterns=[
            "model_index.json",
            "scheduler/*.json",
            "tokenizer/*",
            "text_encoder/*.json",
            "text_encoder/*.safetensors",
            "transformer/*.json",
            "transformer/*.safetensors",
            "vae/*.json",
            "vae/*.safetensors",
        ],
    )
    if staging != args.directory:
        for source in staging.rglob("*"):
            relative = source.relative_to(staging)
            if source.is_file() and ".cache" not in relative.parts:
                destination = args.directory / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
                if source.stat().st_size != destination.stat().st_size:
                    raise IOError(f"Incomplete copy: {destination}")
    (args.directory / "download_provenance.json").write_text(
        json.dumps({"model_id": MODEL_ID, "revision": MODEL_REVISION}, indent=2) + "\n"
    )
