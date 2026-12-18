import argparse
import json
from pathlib import Path

from protocol import make_splits, validate_manifest, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sd3.json")
    parser.add_argument("--output", default="data")
    args = parser.parse_args()

    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "parti_manifest.json"
    if not manifest.exists():
        revision = HfApi().dataset_info("nateraw/parti-prompts").sha
        dataset = load_dataset("nateraw/parti-prompts", revision=revision, split="train")
        write_json(
            manifest,
            {
                "dataset_id": "nateraw/parti-prompts",
                "revision": revision,
                "split_seed": 20261116,
                "source_rows": len(dataset),
                "splits": make_splits(dataset, 20261116),
            },
        )
        print(f"Wrote {manifest}", flush=True)
    validate_manifest(json.loads(manifest.read_text()))
    config = json.loads(Path(args.config).read_text())
    if Path(config["model_id"]).is_dir():
        raise ValueError(
            "For local weights, set model_revision to an explicit checksum identifier and use the config directly"
        )
    revision = HfApi().model_info(config["model_id"]).sha
    hf_hub_download(config["model_id"], "model_index.json", revision=revision)
    config["model_revision"] = revision
    target = out / (Path(args.config).stem + ".resolved.json")
    if target.exists() and json.loads(target.read_text()) != config:
        raise FileExistsError(f"Refusing to replace a different resolved config: {target}")
    write_json(target, config)
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
