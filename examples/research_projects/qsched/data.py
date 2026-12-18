"""Pinned data and disjoint experiment partitions."""

import json
import random
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download
from protocol import digest


def splits(config):
    dci = Path(
        hf_hub_download(
            "mit-han-lab/svdquant-datasets",
            "sDCI.yaml",
            repo_type="dataset",
            revision=config["calibration_revision"],
            local_files_only=True,
        )
    )
    mjhq = Path(
        hf_hub_download(
            "playgroundai/MJHQ-30K",
            "meta_data.json",
            repo_type="dataset",
            revision=config["benchmark_revision"],
            local_files_only=True,
        )
    )
    captions = yaml.safe_load(dci.read_text())
    metadata = json.loads(mjhq.read_text())
    ids = list(metadata)
    random.Random(0).shuffle(ids)
    official = sorted(ids[:5000])
    random.Random(config["split_seed"]).shuffle(official)
    used = set()

    def take(entries, count):
        rows = []
        for key, prompt, category in entries:
            text = " ".join(prompt.split())
            if text in used or not text:
                continue
            used.add(text)
            rows.append({"id": key, "prompt": prompt, "category": category, "seed": config["image_seed"]})
            if len(rows) == count:
                return rows
        raise ValueError("Insufficient distinct prompts")

    calibration = take(((str(k), v, "sDCI") for k, v in captions.items()), config["calibration_count"])
    n = config["smoke_count"] + config["validation_count"] + config["test_count"]
    mj_cases = take(((i, metadata[i]["prompt"], metadata[i]["category"]) for i in official), n)
    smoke = config["smoke_count"]
    validation = smoke + config["validation_count"]
    return {
        "calibration": calibration,
        "smoke": mj_cases[:smoke],
        "validation": mj_cases[smoke:validation],
        "test": mj_cases[validation:],
        "dataset_hashes": {"sdci": digest(dci), "mjhq": digest(mjhq)},
    }
