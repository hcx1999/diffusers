"""Download pinned model and metadata, then optionally fetch selected FID references."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from data import splits
from huggingface_hub import hf_hub_download, snapshot_download
from protocol import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/preparation"))
    parser.add_argument("--references", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    model = snapshot_download(
        config["model"],
        revision=config["revision"],
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "tokenizer_2/*",
            "text_encoder*/config.json",
            "unet/config.json",
            "vae/config.json",
            "*.fp16.safetensors",
        ],
        max_workers=6,
    )
    hf_hub_download(
        "mit-han-lab/svdquant-datasets", "sDCI.yaml", repo_type="dataset", revision=config["calibration_revision"]
    )
    mjhq = hf_hub_download(
        "playgroundai/MJHQ-30K", "meta_data.json", repo_type="dataset", revision=config["benchmark_revision"]
    )
    parts = splits(config)
    write_json(args.output / "splits.json", parts)
    print("Model snapshot", model)
    print("Partition counts", {k: len(v) for k, v in parts.items() if k != "dataset_hashes"})
    if args.references:
        manifest = args.output / "reference_manifest.json"
        write_json(manifest, [{**c, "split": name} for name in ("validation", "test") for c in parts[name]])
        subprocess.run(
            [
                sys.executable,
                "fetch_references.py",
                "--metadata",
                mjhq,
                "--manifest",
                str(manifest),
                "--output",
                str(args.output / "references"),
                "--download",
                "--workers",
                "8",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
