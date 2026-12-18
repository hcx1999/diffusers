"""Verify saved generations and calculate prompt-paired quality and speed intervals."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def need(condition, message):
    if not condition:
        raise ValueError(message)



def audit_search(run, manifest, parameters):
    protocol = json.loads((run / "calibration_protocol.json").read_text())
    expected = {c["id"]: c["seed"] for c in manifest["calibration"]}
    need(set(protocol["prompts"]) == set(expected), "Search protocol uses different prompts")
    groups = defaultdict(list)
    for line in (run / "search.jsonl").open():
        row = json.loads(line)
        name = row["method"]
        need(row["trial"] == len(groups[name]), f"Missing search trial for {name}")
        need({r["case"]: r["seed"] for r in row["scores"]} == expected, f"Search rows differ for {name}")
        need(len(row["scores"]) == len(expected), f"Duplicate calibration cases for {name}")
        for score in row["scores"]:
            need(np.isclose(score["jaq"], score["aqmap"] + 2 * score["hpsv2_1"]), f"Invalid JAQ for {name}")
        need(np.isclose(row["jaq"], np.mean([r["jaq"] for r in row["scores"]])), f"JAQ mean differs for {name}")
        groups[name].append(row)
    need(set(groups) == {k for k in parameters if not k.startswith("fp16_")}, "Search methods differ from parameters")
    for name, rows in groups.items():
        need(len(rows) == protocol["trials_per_arm"], f"Search budget differs for {name}")
        need(max(rows, key=lambda r: r["jaq"])["schedule"] == parameters[name], f"Wrong calibration winner for {name}")


def audit(run, stage):
    root = run / stage
    manifest = json.loads((run / "splits.json").read_text())
    metadata = json.loads((run / "metadata.json").read_text())
    split = "validation" if stage == "methods" else stage
    seeds = {row["id"]: row["seed"] for row in manifest[split]}
    by_method = json.loads((root / "summary.json").read_text())
    observed = json.loads((root / "observed_denoiser_steps.json").read_text())
    parameters = json.loads((run / "parameters.json").read_text())
    if stage == "methods":
        audit_search(run, manifest, parameters)
    repeats = metadata["config"]["latency_repeats"]
    times, images_by_repeat = defaultdict(dict), defaultdict(dict)
    unique = set()
    memory = defaultdict(list)
    for line in (root / "calls.jsonl").open():
        r = json.loads(line)
        name, case, repeat = (r[field] for field in ("method", "case", "repeat"))
        key = (name, case, repeat)
        need(key not in unique, f"Duplicated timed call {key}")
        unique.add(key)
        need(name in by_method and case in seeds and seeds[case] == r["seed"], f"Unpaired call {key}")
        need(0 <= repeat < repeats and r["steps"] == by_method[name]["steps"], f"Invalid call {key}")
        need(r["latency_s"] > 0 and math.isfinite(r["latency_s"]), f"Bad latency {key}")
        need(not r["timed_compiler_counter_change"], f"Compilation during timed call {key}")
        times[name].setdefault(case, []).append(r["latency_s"])
        memory[name].append(r["peak_combined_mib"])
        images_by_repeat[name, case][repeat] = r["pixel_sha256"]

    scores = defaultdict(dict)
    fields = ("clipscore", "hpsv2_1", "lpips_vs_fp16_4")
    with (root / "quality.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            name, case = row["method"], row["case"]
            key = (name, case)
            need(case not in scores[name] and key in images_by_repeat, f"Unpaired quality row {key}")
            values = [float(row[field]) for field in fields]
            need(all(math.isfinite(v) for v in values), f"Invalid quality row {key}")
            scores[name][case] = values
            with Image.open(root / row["image"]) as img:
                need(img.size == (512, 512), f"Unexpected image size {key}")
                need(hashlib.sha256(img.tobytes()).hexdigest() == images_by_repeat[key][0], f"Image checksum differs {key}")

    for name, result in by_method.items():
        counts = [len(v) for v in times[name].values()]
        need(set(times[name]) == set(scores[name]) == set(seeds), f"Missing paired cases {name}")
        need(all(n == repeats for n in counts), f"Missing repeats {name}")
        calls = [t for pair in times[name].values() for t in pair]
        need(len(calls) == result["calls"], f"Call count differs {name}")
        need(np.isclose(result["mean_s"], np.mean(calls)), f"Mean latency differs {name}")
        need(np.isclose(result["median_s"], np.median(calls)), f"Median latency differs {name}")
        need(np.isclose(result["p95_s"], np.percentile(calls, 95)), f"P95 latency differs {name}")
        need(max(calls) == result["max_s"], f"Max latency differs {name}")
        need(sum(t > 5 for t in calls) == result["over_5s"], f"Long-tail count differs {name}")
        need(sum(t > 3 * result["median_s"] for t in calls) == result["over_3x_median"], f"Long-tail count differs {name}")
        need(result["peak_combined_mib"] == max(memory[name]), f"Peak GPU memory differs {name}")
        ts = [t for _, t in observed[name]]
        need(len(ts) == result["steps"] and all(a > b for a, b in zip(ts, ts[1:])), f"Invalid times {name}")
        frozen = parameters[name]["timesteps"]
        need(frozen is None or frozen == ts, f"Requested and observed times differ {name}")

    if stage != "smoke":
        need(np.load(root / "mjhq_inception_2048.npy", mmap_mode="r").shape == (len(seeds), 2048), "Bad FID references")
        for name, result in by_method.items():
            need(result["fid_reference_count"] == len(seeds), f"FID count differs {name}")
            need(math.isfinite(result["fid_subset"]) and result["fid_subset"] >= 0, f"Invalid FID value {name}")
            activations = np.load(root / f"{name}_inception_2048.npy", mmap_mode="r")
            need(activations.shape == (len(seeds), 2048), f"Bad Inception features {name}")

    rng = np.random.default_rng(20261127)
    sampled = rng.integers(len(seeds), size=(3000, len(seeds)))
    means = {name: np.array([np.mean(values[case]) for case in seeds]) for name, values in times.items()}
    paired = {name: np.array([values[case] for case in seeds]) for name, values in scores.items()}

    def interval(values, boot):
        lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
        return {"estimate": float(values), "ci95": [float(lo), float(hi)]}

    comparisons = {}
    for name, result in by_method.items():
        ref = f"fp16_{result['steps']}"
        ratios = means["fp16_4"][sampled].mean(1) / means[name][sampled].mean(1)
        row = {"speedup_vs_fp16_4": interval(means["fp16_4"].mean() / means[name].mean(), ratios)}
        for control in dict.fromkeys(("fp16_4", ref)):
            if control == name:
                continue
            delta = paired[name] - paired[control]
            for i, metric in enumerate(fields):
                d = delta[:, i]
                row[f"delta_{metric}_vs_{control}"] = interval(d.mean(), d[sampled].mean(1))
            if "fid_subset" in result:
                row[f"delta_subset_fid_vs_{control}"] = result["fid_subset"] - by_method[control]["fid_subset"]
        comparisons[name] = row
    result = {
        "prompts": len(seeds),
        "methods": len(by_method),
        "timed_calls": len(unique),
        "same_pixel_hash_for_all_repeats": sum(len(set(hashes.values())) == 1 for hashes in images_by_repeat.values()),
        "method_prompt_pairs": len(images_by_repeat),
        "comparisons": comparisons,
    }
    (root / "paired_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("stage", choices=("smoke", "validation", "methods", "test"))
    args = parser.parse_args()
    checked = audit(args.run, args.stage)
    print(f"Verified {checked['timed_calls']} calls across {checked['prompts']} prompts and {checked['methods']} methods")
