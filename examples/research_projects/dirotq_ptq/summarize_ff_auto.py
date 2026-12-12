"""Aggregate the two paired A100 shards and validate the held-out comparison."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from score_screening import bootstrap
from screening_plan import fingerprint, normalized


def summarize(folder):
    plan = json.loads((folder.parent / "plan.json").read_text())
    selection = json.loads((folder / "auto_refine.json").read_text())
    runs = [json.loads((folder / f"auto_eval_{shard}.json").read_text()) for shard in (0, 1)]
    choices = runs[0]["choices"]
    aliases = runs[0]["aliases"]
    source_hashes = {**selection["source_sha256"], "benchmark_ff_auto.py": runs[0]["source_sha256"]}
    for filename, digest in source_hashes.items():
        if hashlib.sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source mismatch: {filename}")
    seen = {normalized(r["prompt"]) for r in plan["calibration"] + plan["evaluation"]}
    records = []
    for shard, report in enumerate(runs):
        if (
            report["status"] != "complete"
            or report["shard"] != shard
            or report["selection_sha256"] != fingerprint(selection)
            or report["plan_sha256"] != fingerprint(plan)
            or report["settings"] != plan["settings"]
            or report["source_sha256"] != source_hashes["benchmark_ff_auto.py"]
            or report["choices"] != choices
            or report["aliases"] != aliases
        ):
            raise ValueError("Incompatible benchmark reports")
        counts = Counter(row["category"] for row in report["records"])
        if len(counts) != 10 or set(counts.values()) != {2}:
            raise ValueError("Expected two prompts per category on each GPU")
        for row in report["records"]:
            text = normalized(row["prompt"])
            if text in seen or sorted(row["order"]) != sorted(choices):
                raise ValueError("Duplicate prompt or unpaired measurement")
            seen.add(text)
            records.append({"shard": shard, **row})
    if len({r["id"] for r in records}) != 40:
        raise ValueError("Duplicate test IDs")
    if choices[aliases.get("auto", "auto")] != selection["selected"]["layers"]:
        raise ValueError("Tested policy differs from the frozen selection")
    strata = [f"{r['shard']}-{r['category']}" for r in records]
    metrics = {}
    for mode in choices:
        values = {key: np.array([r[mode][key] for r in records]) for key in ("seconds", "clip", "lpips")}
        if not all(np.isfinite(v).all() for v in values.values()) or np.any(values["seconds"] <= 0):
            raise ValueError("Invalid measurement")
        if len({r[mode]["rgb_sha256"] for r in records}) != len(records):
            raise ValueError("Duplicate image within a method")
        metrics[mode] = values
    rows = {}
    for mode, values in metrics.items():
        row = {key: float(v.mean()) for key, v in values.items()}
        row["per_shard_seconds"] = [float(values["seconds"][i : i + 20].mean()) for i in (0, 20)]
        row["comparisons"] = {}
        for other, base in metrics.items():
            if mode == other:
                continue
            saving = base["seconds"] - values["seconds"]
            row["comparisons"][other] = {
                "saving_ms": bootstrap(saving * 1000, strata),
                "reduction_pct": float(100 * saving.mean() / base["seconds"].mean()),
                "faster_count": int((saving > 0).sum()),
                "clip_delta": bootstrap(values["clip"] - base["clip"], strata),
                "lpips_delta": bootstrap(values["lpips"] - base["lpips"], strata),
            }
        rows[mode] = row
    return {
        "choices": choices,
        "aliases": aliases,
        "count": len(records),
        "results": rows,
        "selection_sha256": fingerprint(selection),
        "source_sha256": source_hashes,
        "bootstrap": "10000 paired resamples stratified by category and GPU, percentile 95% intervals",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    summary = summarize(args.folder)
    (args.folder / "auto_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(summary["aliases"])
    for name, row in summary["results"].items():
        print(name, row["seconds"], row["clip"], row["lpips"], row["per_shard_seconds"])
        if name != "fp16":
            print(row["comparisons"]["fp16"])
