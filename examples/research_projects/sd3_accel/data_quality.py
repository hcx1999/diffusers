import argparse
import csv
import gc
import hashlib
import importlib
import json
import math
import os
import random
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

ROOT = Path(__file__).resolve().parent
QSCHED = ROOT.parent / "qsched"
PROJECT = ROOT.parents[3]
MJHQ_REVISION = "15b0a659e066e763d0e9a6cd8f00e25f8af5e084"
SDCI_REVISION = "35636da44cdc7cef8916b122a12e4aa9e2df80c1"
DEFAULT_COUNTS = {"calibration": 48, "smoke": 12, "validation": 120, "test": 500}
DEFAULT_PREPARATION = ROOT / "outputs" / "preparation"


def file_sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def normalized_prompt(prompt):
    return " ".join(prompt.split()).casefold()


def historical_exclusions(metadata, historical_root=QSCHED / "outputs"):
    ids, prompts, sources = set(), set(), {}
    historical_root = Path(historical_root)

    def add_case(row):
        if not isinstance(row, dict):
            return
        key = row.get("id", row.get("case"))
        if key in metadata:
            ids.add(key)
            prompts.add(normalized_prompt(metadata[key]["prompt"]))
        if isinstance(row.get("prompt"), str):
            prompts.add(normalized_prompt(row["prompt"]))

    for path in sorted(historical_root.rglob("splits.json")):
        data = json.loads(path.read_text())
        for split in DEFAULT_COUNTS:
            for row in data.get(split, []):
                add_case(row)
        sources[str(path.resolve())] = file_sha256(path)
    for path in sorted(historical_root.rglob("calls.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                add_case(json.loads(line))
        sources[str(path.resolve())] = file_sha256(path)
    for path in sorted(historical_root.rglob("calibration_prompts.json")):
        data = json.loads(path.read_text())
        for value in data.get("prompts", []) if isinstance(data, dict) else data:
            if isinstance(value, str):
                prompts.add(normalized_prompt(value))
            else:
                add_case(value)
        sources[str(path.resolve())] = file_sha256(path)
    generated = []
    for path in sorted(historical_root.rglob("*.png")):
        found = {key for key in re.findall(r"[0-9a-f]{40}", str(path.relative_to(historical_root))) if key in metadata}
        if found:
            generated.append(str(path.resolve()))
        for key in found:
            ids.add(key)
            prompts.add(normalized_prompt(metadata[key]["prompt"]))
    if not sources:
        raise ValueError("Historical experiment manifests are missing; cannot establish fresh holdout")
    return {
        "ids": sorted(ids),
        "normalized_prompts": sorted(prompts),
        "source_sha256": sources,
        "generated_png_paths": generated,
        "policy": "Exclude every reserved historical split, actual timed case and saved image; cached-only official5000 rows remain eligible",
    }


def build_manifest(metadata, sdci, excluded_ids, excluded_prompts, counts=None, split_seed=20261201):
    counts = dict(DEFAULT_COUNTS if counts is None else counts)
    if set(counts) != set(DEFAULT_COUNTS) or any(not isinstance(n, int) or n <= 0 for n in counts.values()):
        raise ValueError("Require positive calibration/smoke/validation/test counts")
    excluded_ids = set(excluded_ids)
    used = {normalized_prompt(p) for p in excluded_prompts}
    ids = list(metadata)
    random.Random(0).shuffle(ids)
    pool = sorted(ids[:5000])
    random.Random(split_seed).shuffle(pool)
    calibration_ids = sorted(sdci, key=str)
    random.Random(split_seed + 1).shuffle(calibration_ids)

    def take(entries, count):
        rows = []
        for key, prompt, category in entries:
            text = normalized_prompt(prompt)
            if key in excluded_ids or not text or text in used:
                continue
            used.add(text)
            rows.append({"id": str(key), "prompt": prompt, "category": category, "seed": 42})
            if len(rows) == count:
                return rows
        raise ValueError("Insufficient independent prompts after historical exclusions")

    calibration = take(((str(k), sdci[k], "sDCI") for k in calibration_ids), counts["calibration"])
    benchmark = take(
        ((k, metadata[k]["prompt"], metadata[k]["category"]) for k in pool),
        sum(counts[k] for k in ("smoke", "validation", "test")),
    )
    smoke_end = counts["smoke"]
    validation_end = smoke_end + counts["validation"]
    return {
        "calibration": calibration,
        "smoke": benchmark[:smoke_end],
        "validation": benchmark[smoke_end:validation_end],
        "test": benchmark[validation_end:],
    }


def cached_reference_index(historical_root=QSCHED / "outputs"):
    index = {}
    for path in sorted(Path(historical_root).rglob("references.json")):
        data = json.loads(path.read_text())
        for row in data.get("records", []):
            source = Path(row["path"])
            if not source.is_file():
                continue
            if row["id"] in index and row["sha256"] != index[row["id"]]["sha256"]:
                raise ValueError("Cached references disagree for the same MJHQ ID")
            index[row["id"]] = {**row, "reference_manifest": str(path.resolve())}
    return index


def stage_references(manifest, index, destination):
    from PIL import Image

    destination = Path(destination)
    records, missing = [], []
    for split in ("smoke", "validation", "test"):
        for case in manifest[split]:
            source = index.get(case["id"])
            if source is None:
                missing.append({**case, "split": split})
                continue
            if normalized_prompt(source["prompt"]) != normalized_prompt(case["prompt"]) or source["category"] != case["category"]:
                raise ValueError("Cached reference caption/category changed")
            path = Path(source["path"])
            sha = file_sha256(path)
            if sha != source["sha256"]:
                raise ValueError("Cached reference file hash mismatch")
            with Image.open(path) as image:
                if image.format != "JPEG" or image.size != (source["width"], source["height"]):
                    raise ValueError("Cached reference image format/size changed")
                image.verify()
            target = destination / split / f"{case['id']}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or target.is_symlink():
                if file_sha256(target) != sha:
                    raise ValueError("Staged reference file hash mismatch")
            else:
                target.symlink_to(path.resolve())
            records.append(
                {
                    **case,
                    "split": split,
                    "path": str(target.absolute()),
                    "source_path": str(path.resolve()),
                    "source_manifest": source.get("reference_manifest"),
                    "sha256": sha,
                    "width": source["width"],
                    "height": source["height"],
                }
            )
    audit = {"reused": len(records), "missing": missing, "records": records}
    write_json(destination / "references.json", audit)
    return audit


def prepare_data(output=DEFAULT_PREPARATION, split_seed=20261201, download_missing=False):
    import yaml
    from huggingface_hub import hf_hub_download

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cache = PROJECT / "cache" / "huggingface" / "hub"
    mjhq = Path(hf_hub_download("playgroundai/MJHQ-30K", "meta_data.json", repo_type="dataset", revision=MJHQ_REVISION, cache_dir=cache, local_files_only=True))
    sdci = Path(hf_hub_download("mit-han-lab/svdquant-datasets", "sDCI.yaml", repo_type="dataset", revision=SDCI_REVISION, cache_dir=cache, local_files_only=True))
    metadata = json.loads(mjhq.read_text())
    exclusions = historical_exclusions(metadata)
    manifest = build_manifest(metadata, yaml.safe_load(sdci.read_text()), exclusions["ids"], exclusions["normalized_prompts"], split_seed=split_seed)
    manifest["provenance"] = {
        "schema_version": 1,
        "split_seed": split_seed,
        "image_seed": 42,
        "counts": DEFAULT_COUNTS,
        "mjhq_revision": MJHQ_REVISION,
        "sdci_revision": SDCI_REVISION,
        "dataset_sha256": {"mjhq": file_sha256(mjhq), "sdci": file_sha256(sdci)},
        "excluded_historical_mjhq_ids": len(exclusions["ids"]),
        "excluded_historical_normalized_prompts": len(exclusions["normalized_prompts"]),
        "historical_source_sha256": exclusions["source_sha256"],
        "preparation_source_sha256": file_sha256(__file__),
    }
    for name in ("manifest.json", "splits.json"):
        path = output / name
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Existing independent manifest differs; choose a new preparation directory")
        write_json(path, manifest)
    write_json(output / "historical_exclusions.json", exclusions)
    index = cached_reference_index()
    audit = stage_references(manifest, index, output / "references")
    initial_reused = audit["reused"]
    if audit["missing"] and download_missing:
        missing_manifest = output / "missing_reference_manifest.json"
        write_json(missing_manifest, audit["missing"])
        subprocess.run(
            [sys.executable, "-B", str(QSCHED / "fetch_references.py"), "--metadata", str(mjhq), "--manifest", str(missing_manifest), "--output", str(output / "downloaded_references"), "--download", "--workers", "8"],
            check=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        downloaded = output / "downloaded_references" / "references.json"
        for row in json.loads(downloaded.read_text())["records"]:
            index[row["id"]] = {**row, "reference_manifest": str(downloaded.resolve())}
        audit = stage_references(manifest, index, output / "references")
    check = {
        "status": "complete" if not audit["missing"] else "missing_references",
        "manifest_sha256": file_sha256(output / "manifest.json"),
        "reference_manifest_sha256": file_sha256(output / "references" / "references.json"),
        "counts": {k: len(manifest[k]) for k in DEFAULT_COUNTS},
        "historical_mjhq_id_overlap": 0,
        "historical_normalized_prompt_overlap": 0,
        "cached_reference_count": initial_reused,
        "downloaded_reference_count": audit["reused"] - initial_reused,
        "missing_reference_count": len(audit["missing"]),
        "reference_directory": str((output / "references").resolve()),
    }
    write_json(output / "preparation_audit.json", check)
    print(json.dumps(check, indent=2), flush=True)
    return manifest


def _historical_import(name):
    path = str(QSCHED)
    if path not in sys.path:
        sys.path.insert(0, path)
    qec = str(ROOT.parent / "quant_error_compensation")
    if qec not in sys.path:
        sys.path.append(qec)
    return importlib.import_module(name)


def score_saved_images(stage_dir, cases, methods, baseline, references_dir, deadline=lambda: None):
    import numpy as np
    import torch
    from PIL import Image

    fp16_metrics = _historical_import("fp16_metrics")
    distribution = _historical_import("distribution")
    stage_dir, references_dir = Path(stage_dir), Path(references_dir)
    methods = list(methods)
    if not cases or len(set(methods)) != len(methods) or baseline not in methods:
        raise ValueError("Require nonempty cases, unique methods and a baseline method")
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate evaluation cases")
    reference_audit = json.loads((references_dir.parent / "references.json").read_text())
    reference_rows = {(r["split"], r["id"]): r for r in reference_audit["records"]}
    reference_hashes, image_hashes = {}, {}
    for case in cases:
        key = (references_dir.name, case["id"])
        reference = reference_rows[key]
        if normalized_prompt(reference["prompt"]) != normalized_prompt(case["prompt"]) or reference["seed"] != case["seed"]:
            raise ValueError("Reference case differs from evaluation manifest")
        path = references_dir / f"{case['id']}.jpg"
        sha = file_sha256(path)
        if sha != reference["sha256"]:
            raise ValueError("Exact MJHQ reference hash changed")
        reference_hashes[case["id"]] = sha
        size = None
        for method in methods:
            path = stage_dir / "images" / method / f"{case['id']}.png"
            with Image.open(path) as image:
                if image.format != "PNG" or image.mode != "RGB":
                    raise ValueError("Expected original RGB PNG generations")
                if size is not None and image.size != size:
                    raise ValueError("Paired generation resolutions differ")
                size = image.size
                image.verify()
            image_hashes[str(path.relative_to(stage_dir))] = file_sha256(path)
    quality = []
    metrics = fp16_metrics.FewStepMetrics()
    with torch.inference_mode():
        for start in range(0, len(cases), 16):
            deadline()
            batch = cases[start : start + 16]
            text = metrics.text_features([c["prompt"] for c in batch])
            for index, case in enumerate(batch):
                images = []
                for method in methods:
                    with Image.open(stage_dir / "images" / method / f"{case['id']}.png") as image:
                        images.append(image.convert("RGB"))
                scores = metrics.score(images, text[index : index + 1].expand(len(methods), -1))
                ref = images[methods.index(baseline)]
                for method, image, score in zip(methods, images, scores):
                    values = {
                        "clipscore": score["clipscore"],
                        "hpsv2_1": score["hpsv2_1"],
                        "clip_iqa": score["clip_iqa"],
                        "jaq_clip_proxy": score["jaq"],
                        "lpips_vs_reference": 0.0 if method == baseline else metrics.lpips(ref, image),
                    }
                    if not all(math.isfinite(v) for v in values.values()):
                        raise ValueError("Non-finite quality metric")
                    quality.append({"id": case["id"], "case": case["id"], "prompt": case["prompt"], "seed": case["seed"], "method": method, **values})
                print(f"quality {start + index + 1}/{len(cases)} {case['id']}", flush=True)
        assets = {
            "hpsv2_1_sha256": file_sha256(metrics.jaq.hps_checkpoint),
            "aqmap_loaded_but_not_scored_sha256": file_sha256(metrics.jaq.aq_checkpoint),
        }
    del metrics
    gc.collect()
    torch.cuda.empty_cache()
    with (stage_dir / "quality.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(quality[0]))
        writer.writeheader()
        writer.writerows(quality)
    summary = {}
    for method in methods:
        rows = [r for r in quality if r["method"] == method]
        summary[method] = {
            "cases": len(rows),
            **{name: float(np.mean([r[name] for r in rows])) for name in ("clipscore", "hpsv2_1", "clip_iqa", "jaq_clip_proxy", "lpips_vs_reference")},
        }
    distribution.score_stage(summary, references_dir, cases, stage_dir, deadline)
    for name in ("mjhq", *methods):
        path = stage_dir / f"{name}_inception_2048.npy"
        if np.load(path, mmap_mode="r").shape != (len(cases), 2048):
            raise ValueError("Saved FID features have an unexpected shape")
    write_json(stage_dir / "quality_summary.json", summary)
    write_json(stage_dir / "quality_cases.json", cases)
    qm = _historical_import("quality_metrics")
    lpips = importlib.import_module("lpips")
    checkpoints = Path(torch.hub.get_dir()) / "checkpoints"
    write_json(
        stage_dir / "quality_metadata.json",
        {
            "status": "complete",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "clip": {"model": qm.CLIP_ID, "revision": qm.CLIP_REVISION, "definition": "max(100*cos(image,text),0)"},
            "hpsv2_1": "cosine similarity with cached HPSv2.1; unchanged FewStepMetrics",
            "jaq_clip_proxy": "CLIPScore/100+2*CLIP-IQA; this field is not paper AQ-MAP JAQ",
            "lpips": {"net": "alex", "version": "0.1", "baseline": baseline, "input": "native RGB [-1,1]", "weights_sha256": file_sha256(Path(lpips.__file__).parent / "weights" / "v0.1" / "alex.pth"), "alexnet_sha256": {p.name: file_sha256(p) for p in checkpoints.glob("alexnet*.pth")}},
            "fid": "pytorch-fid 2048-dimensional Inception, exact finite-sample low-rank FID, selected same-split MJHQ references",
            "fid_case_order": [c["id"] for c in cases],
            "reference_directory": str(references_dir.resolve()),
            "reference_sha256": reference_hashes,
            "generation_png_sha256": image_hashes,
            "source_sha256": {str(path): file_sha256(path) for path in (Path(__file__), QSCHED / "fp16_metrics.py", QSCHED / "metrics.py", QSCHED / "official_jaq.py", QSCHED / "distribution.py")},
            "metric_assets": assets,
            "precision": {"matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32},
        },
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_PREPARATION)
    parser.add_argument("--split-seed", type=int, default=20261201)
    parser.add_argument("--download-missing", action="store_true")
    args = parser.parse_args()
    prepare_data(args.output, args.split_seed, args.download_missing)


if __name__ == "__main__":
    main()
