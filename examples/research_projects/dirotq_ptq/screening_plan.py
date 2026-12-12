import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import yaml
from prepare_model import MODEL_ID, MODEL_REVISION
from reference import REFERENCE_COMMIT


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normalized(text):
    return " ".join(text.lower().split())


def build_plan(reference):
    calibration_path = reference / "models/pixart-sigma/calib_prompts.yaml"
    evaluation_path = reference / "datasets/mjhq_5000_samples.json"
    calibration = [
        {"id": str(key), "prompt": value, "seed": 7100 + index}
        for index, (key, value) in enumerate(yaml.safe_load(calibration_path.read_text()).items())
    ]
    calibration_text = {normalized(item["prompt"]) for item in calibration}
    groups = defaultdict(list)
    seen = set()
    for key, item in sorted(json.loads(evaluation_path.read_text()).items()):
        text = normalized(item["prompt"])
        if text in calibration_text or text in seen:
            continue
        seen.add(text)
        groups[item["category"]].append(
            {"id": key, **item, "seed": int(fingerprint({"id": key, "seed": 20261212})[:8], 16) % 2**31}
        )
    selected = []
    for category, items in sorted(groups.items()):
        selected.extend(sorted(items, key=lambda item: fingerprint({"select": item["id"], "seed": 20261212}))[:20])
    if len(calibration) != 128 or len(groups) != 10 or len(selected) != 200:
        raise ValueError("Expected 128 calibration captions and 20 test captions in each of 10 categories")
    return {
        "format_version": 1,
        "purpose": "200-prompt quality screening and kernel feasibility; not final noninferiority evidence",
        "author_commit": REFERENCE_COMMIT,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "prompt_source": "author-pinned MJHQ-5000 subset; MJHQ reference images are Midjourney-generated",
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in [calibration_path, evaluation_path]
        },
        "calibration": calibration,
        "evaluation": selected,
        "settings": {
            "height": 1024,
            "width": 1024,
            "num_inference_steps": 20,
            "guidance_scale": 4.5,
            "clean_caption": False,
        },
        "generator_device": "cpu",
        "batch_size": 1,
        "tf32": False,
        "metrics": ["CLIPScore_ViT_L_14_0_to_100", "LPIPS_alexnet", "PSNR_RGB_uint8"],
        "statistics": "paired stratified bootstrap by category; 10000 resamples; 95% intervals",
        "quality_gate": "screening only; no formal noninferiority claim without agreed margins and human ratings",
        "fid": "not computed for 200 images; reserve distribution-level evaluation for the larger benchmark",
        "runtime_gate": "native low-bit results must use the evaluated deployed checkpoint; kernel-only timings are not pipeline speedups",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=Path(__file__).parent / "work/DiRotQ")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(build_plan(args.reference), stream, indent=2, ensure_ascii=False)
        stream.write("\n")
