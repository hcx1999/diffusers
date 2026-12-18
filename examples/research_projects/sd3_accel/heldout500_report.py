"""Audit the completed held-out run and export the report artifacts on CPU."""

import argparse
import csv
import json
import shutil
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import rankdata


research = Path(__file__).resolve().parents[1]
sys.path.extend(str(research / name) for name in ("qsched", "quant_error_compensation"))

from heldout500 import (  # noqa: E402
    BASE28,
    EAGER,
    FAST,
    MAIN,
    STOCK12,
    STOCK14,
    measurement_order,
    read_json,
    validate_call,
)
from sd3_runtime import summarize, write_csv, write_json  # noqa: E402


LABELS = {
    EAGER: "Eager 28-step",
    BASE28: "Compiled 28-step",
    MAIN: "FBC 0.06",
    STOCK14: "Stock 14-step",
    FAST: "FBC 0.08",
    STOCK12: "Stock 12-step",
}
MATCHES = ((MAIN, STOCK14), (FAST, STOCK12))
QUALITY = ("hpsv2_1", "clipscore", "lpips_vs_reference")
TIMING = {"mean_ms": np.mean, "median_ms": np.median, "p95_ms": lambda x, axis: np.percentile(x, 95, axis=axis)}


def audit_and_load(out, plan):
    methods = [m["name"] for m in plan["methods"]]
    ids = [case["id"] for case in plan["cases"]]
    repeats = plan["config"]["repeats"]
    records = {}
    with (out / "calls.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["method"], row["case"], row["repeat"])
            if key in records:
                raise ValueError(f"Duplicate timed call: {key}")
            records[key] = row
    for case, repeat, order in measurement_order(plan):
        for position, method in enumerate(order):
            validate_call(records[method["name"], case["id"], repeat], case, method, repeat, position)
    if len(records) != len(ids) * len(methods) * repeats:
        raise ValueError("Unexpected number of held-out timing records")

    scores = {}
    with (out / "quality.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["method"], row["case"])
            if key in scores or (key[0], key[1], 0) not in records:
                raise ValueError(f"Unexpected quality record: {key}")
            scores[key] = {metric: float(row[metric]) for metric in QUALITY}
    if len(scores) != len(ids) * len(methods):
        raise ValueError("Incomplete held-out quality coverage")
    quality_meta = read_json(out / "quality_metadata.json")
    if set(quality_meta["reference_sha256"]) != set(ids) or len(quality_meta["generation_png_sha256"]) != len(scores):
        raise ValueError("Quality hashes do not cover the frozen evaluation")
    values = {
        name: {
            "latency_ms": np.array([[records[name, case, rep]["latency_ms"] for rep in range(repeats)] for case in ids]),
            **{metric: np.array([scores[name, case][metric] for case in ids]) for metric in QUALITY},
        }
        for name in methods
    }
    return records, values


def interval(point, samples):
    return {"estimate": float(point), "paired_ci95": np.percentile(samples, [2.5, 97.5]).tolist()}


def bootstrap(values, plan):
    count = len(plan["cases"])
    iterations = plan["bootstrap_samples"]
    seed = plan["bootstrap_seed"]
    indexes = np.random.default_rng(seed).integers(0, count, size=(iterations, count))
    observed, sampled = {}, {}
    for name, metrics in values.items():
        latency = metrics["latency_ms"]
        calls = latency[indexes].reshape(iterations, -1)
        observed[name] = {**{k: fn(latency, axis=None) for k, fn in TIMING.items()},
                          **{k: np.mean(metrics[k]) for k in QUALITY}}
        sampled[name] = {**{k: fn(calls, axis=1) for k, fn in TIMING.items()},
                         **{k: np.mean(metrics[k][indexes], axis=1) for k in QUALITY}}
    pairs = [*MATCHES, (BASE28, EAGER), (MAIN, EAGER), (MAIN, BASE28), (FAST, EAGER), (FAST, BASE28)]
    comparisons = []
    for candidate, control in pairs:
        a, b = observed[candidate], observed[control]
        sa, sb = sampled[candidate], sampled[control]
        differences = {k: interval(a[k] - b[k], sa[k] - sb[k]) for k in a}
        comparisons.append({
            "candidate": candidate,
            "control": control,
            "candidate_minus_control": differences,
            "speedup_mean": interval(b["mean_ms"] / a["mean_ms"], sb["mean_ms"] / sa["mean_ms"]),
            "hps_relative_change_pct": interval(100 * (a["hpsv2_1"] / b["hpsv2_1"] - 1),
                                                100 * (sa["hpsv2_1"] / sb["hpsv2_1"] - 1)),
        })
    return {
        "resamples": iterations,
        "seed": seed,
        "paired_prompts": count,
        "latency_repeats_per_prompt": plan["config"]["repeats"],
        "resampling_unit": "prompt; all methods and both latency repeats are resampled together",
        "interval": "percentile 95%, pointwise",
        "fid_inference": "Subset FID is reported descriptively on the fixed 500 references",
        "comparisons": comparisons,
    }


def summarize_run(out, plan, records, values):
    image_scores = read_json(out / "quality_summary.json")
    grouped = defaultdict(list)
    for row in records.values():
        grouped[row["method"]].append(row)
    reference_ms = {m: float(values[m]["latency_ms"].mean()) for m in (EAGER, BASE28)}
    reference_hps = {m: float(values[m]["hpsv2_1"].mean()) for m in (EAGER, BASE28)}
    rows, tails = [], {}
    for method in plan["methods"]:
        name = method["name"]
        stats = summarize(values[name]["latency_ms"].ravel())
        quality = image_scores[name]
        if quality["cases"] != len(plan["cases"]) or quality["fid_reference_count"] != len(plan["cases"]):
            raise ValueError("Summary or FID coverage differs from the frozen held-out split")
        for metric in QUALITY:
            if not np.isclose(quality[metric], values[name][metric].mean()):
                raise ValueError(f"Quality aggregate differs from per-prompt results: {name} {metric}")
        calls = sorted(grouped[name], key=lambda r: r["latency_ms"], reverse=True)
        slow = [r for r in calls if r["latency_ms"] > min(5000, 3 * stats["median_ms"])]
        identical = sum(records[name, c["id"], 0]["pixel_sha256"] == records[name, c["id"], 1]["pixel_sha256"]
                        for c in plan["cases"])
        call_fields = ("case", "repeat", "position", "attempt", "latency_ms", "peak_mib", "cache_hits")
        tails[name] = {
            "stats": stats,
            "p99_ms": float(np.percentile(values[name]["latency_ms"], 99)),
            "images_matching_across_repeats": identical,
            "slowest_ten": [{k: r[k] for k in call_fields} for r in calls[:10]],
            "flagged_calls": [{k: r[k] for k in call_fields} for r in slow],
        }
        rows.append({
            "name": name, "label": LABELS[name], "steps": method["steps"], "shift": method["shift"],
            "fbc_threshold": method["value"]["threshold"], "prompts": quality["cases"], **stats,
            "speedup_vs_eager28": reference_ms[EAGER] / stats["mean_ms"],
            "speedup_vs_compiled28": reference_ms[BASE28] / stats["mean_ms"],
            **{key: quality[key] for key in (*QUALITY, "fid_subset", "fid_reference_count")},
            "hps_change_vs_eager28_pct": 100 * (quality["hpsv2_1"] / reference_hps[EAGER] - 1),
            "hps_change_vs_compiled28_pct": 100 * (quality["hpsv2_1"] / reference_hps[BASE28] - 1),
            "mean_cache_hits": float(np.mean([r["cache_hits"] for r in calls])),
            "mean_block_forwards": float(np.mean([r["executed_block_forwards"] for r in calls])),
            "peak_mib": max(r["peak_mib"] for r in calls),
        })
    write_json(out / "latency_audit.json", {
        "total_valid_calls": len(records), "timed_compiler_activity": 0,
        "slow_call_rule": "latency > 5 seconds or latency > 3 times the method median; all timed calls retained",
        "attempts": {p.parent.name: read_json(p) for p in sorted((out / "attempts").glob("*/status.json"))},
        "call_counts_by_attempt": dict(Counter(r["attempt"] for r in records.values())),
        "methods": tails,
    })
    return sorted(rows, key=lambda r: r["mean_ms"])


def frontier(rows, metric, higher_is_better):
    sorted_rows = sorted(rows, key=lambda r: (r["mean_ms"], (-1 if higher_is_better else 1) * r[metric]))
    keep = []
    for row in sorted_rows:
        if not keep or (row[metric] > keep[-1][metric] if higher_is_better else row[metric] < keep[-1][metric]):
            keep.append(row)
    return keep


def plot_pareto(out, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), layout="constrained")
    by_name = {r["name"]: r for r in rows}
    for ax, metric, title, higher in zip(
        axes, ("hpsv2_1", "lpips_vs_reference"), ("HPSv2.1 ↑", "LPIPS to compiled 28-step ↓"), (True, False), strict=True
    ):
        points = frontier(rows, metric, higher)
        ax.plot([r["mean_ms"] for r in points], [r[metric] for r in points], color="#718096", linewidth=1.5,
                linestyle="--", label="Pareto frontier", zorder=1)
        for i, (candidate, stock) in enumerate(MATCHES):
            a, b = by_name[candidate], by_name[stock]
            ax.plot([a["mean_ms"], b["mean_ms"]], [a[metric], b[metric]], color="#0b8c83", linewidth=1.2,
                    linestyle=":", zorder=2, label="Matched FBC and stock" if i == 0 else None)
        for row in rows:
            name = row["name"]
            fbc = name in (MAIN, FAST)
            stock = name in (STOCK14, STOCK12)
            dx, dy = (8, 8) if fbc else (7, -14) if stock else (7, 10 if name == BASE28 else -15)
            if higher and name == FAST:
                dy = 15
            if not higher and name == EAGER:
                dy = 9
            if row["mean_ms"] == rows[-1]["mean_ms"]:
                dx = -8
            ax.scatter(row["mean_ms"], row[metric], color="#007c74" if fbc else "#4b5563",
                       marker="D" if fbc else "o", s=55 if fbc else 36, zorder=3)
            ax.annotate(LABELS[name], (row["mean_ms"], row[metric]), xytext=(dx, dy), textcoords="offset points",
                        ha="right" if dx < 0 else "left", fontsize=8.5, color="#00675e" if fbc else "#222a35")
        ax.grid(axis="y", alpha=0.22)
        ax.margins(x=0.10, y=0.24)
        if not higher:
            ax.set_ylim(bottom=-0.035)
        ax.set_xlabel("Mean end-to-end latency (ms)")
        ax.set_ylabel(title)
        ax.legend(loc="best", frameon=False, fontsize=8.5)
    fig.suptitle("SD3 Medium · 500 MJHQ held-out prompts · H100 FP16", fontsize=15, fontweight="bold")
    fig.savefig(out / "pareto_frontier.png", dpi=300, facecolor="white")
    plt.close(fig)


def choose_examples(cases, values):
    hps_gain = values[MAIN]["hpsv2_1"] - values[STOCK14]["hpsv2_1"]
    lpips_gain = values[STOCK14]["lpips_vs_reference"] - values[MAIN]["lpips_vs_reference"]
    ranks = (rankdata(hps_gain) + rankdata(lpips_gain)) / len(cases)
    order = sorted(range(len(cases)), key=lambda i: (
        not (hps_gain[i] > 0 and lpips_gain[i] > 0), -ranks[i], cases[i]["id"]
    ))
    first_by_category = {}
    for i in order:
        first_by_category.setdefault(cases[i]["category"], i)
    selected = list(first_by_category.values())[:6]
    if len(selected) != 6:
        raise ValueError("Need six different MJHQ categories for the qualitative grid")
    return [{**cases[i], "hps_gain": float(hps_gain[i]), "lpips_reduction": float(lpips_gain[i]),
             "rank_score": float(ranks[i])} for i in selected]


def qualitative_grid(out, selected):
    from matplotlib import get_data_path

    columns = (BASE28, STOCK14, MAIN, STOCK12, FAST)
    size, gap, margin, header, caption = 400, 12, 30, 113, 46
    width = 2 * margin + len(columns) * size + (len(columns) - 1) * gap
    height = header + len(selected) * (size + caption) + margin
    sheet = Image.new("RGB", (width, height), "#f8fafc")
    draw = ImageDraw.Draw(sheet)
    fonts = Path(get_data_path()) / "fonts" / "ttf"
    title_font = ImageFont.truetype(fonts / "DejaVuSans-Bold.ttf", 30)
    label_font = ImageFont.truetype(fonts / "DejaVuSans-Bold.ttf", 23)
    body_font = ImageFont.truetype(fonts / "DejaVuSans.ttf", 19)
    draw.text((margin, 19), "SD3 Medium / MJHQ held-out / seed 42", fill="#182334", font=title_font)
    draw.text((margin, 56), "Six category-diverse examples selected for FBC 0.06 gains over 14 steps", fill="#405065", font=body_font)
    for j, name in enumerate(columns):
        x = margin + j * (size + gap)
        draw.text((x, 81), LABELS[name], font=label_font, fill="#00675e" if name in (MAIN, FAST) else "#182334")
    for i, case in enumerate(selected):
        y = header + i * (size + caption)
        for j, name in enumerate(columns):
            with Image.open(out / "images" / name / f"{case['id']}.png") as im:
                sheet.paste(im.resize((size, size), Image.Resampling.LANCZOS), (margin + j * (size + gap), y))
        prefix = f"{case['category']} | ΔHPS {case['hps_gain']:+.4f} | LPIPS reduction {case['lpips_reduction']:+.4f} | "
        words = " ".join(case["prompt"].split())
        while words and draw.textlength(prefix + words, font=body_font) > width - 2 * margin - 25:
            words = words.rsplit(" ", 1)[0] if " " in words else ""
        text = prefix + (words + " …" if words != " ".join(case["prompt"].split()) else words)
        draw.text((margin, y + size + 8), text, fill="#263545", font=body_font)
    sheet.save(out / "qualitative_grid.png", dpi=(300, 300))


def publish_scratch(scratch, out):
    """Consolidate local additions sequentially, after releasing the GPU."""
    outputs = (
        "summary.csv", "paired_bootstrap.json", "pareto_frontier.png", "qualitative_grid.png",
        "qualitative_selection.json", "latency_audit.json", "latency.csv", "timing_complete.json",
        "calls.jsonl", "quality.csv", "quality_summary.json", "quality_cases.json", "quality_metadata.json",
    )
    for src in [*(scratch / name for name in outputs), *sorted(scratch.glob("*_inception_2048.npy"))]:
        target = out / src.name
        temp = target.with_suffix(target.suffix + ".pending")
        shutil.copyfile(src, temp)
        temp.replace(target)
    archive = out / "checkpoint_tail.tar"
    pending = archive.with_suffix(".tar.pending")
    paths = [p for directory, pattern in (("images", "*/*.png"), ("calls", "*/*.json"))
             for p in sorted((scratch / directory).glob(pattern)) if not p.is_symlink()]
    with tarfile.open(pending, "w", format=tarfile.PAX_FORMAT) as tar:
        for p in paths:
            tar.add(p, arcname=str(p.relative_to(scratch)), recursive=False)
    pending.replace(archive)
    write_json(out / "checkpoint_archive.json", {
        "archive": archive.name,
        "files": len(paths),
        "images": sum(p.suffix == ".png" for p in paths),
        "calls": sum(p.suffix == ".json" for p in paths),
        "layout": "Pre-resume checkpoints are in calls/ and images/. The archive contains the remaining checkpoints at the same relative paths. calls.jsonl contains all timings.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    out = args.scratch or args.output
    plan = read_json(out / "frozen_configs.json")
    records, values = audit_and_load(out, plan)
    rows = summarize_run(out, plan, records, values)
    write_csv(out / "summary.csv", rows)
    write_json(out / "paired_bootstrap.json", bootstrap(values, plan))
    plot_pareto(out, rows)
    selected = choose_examples(plan["cases"], values)
    write_json(out / "qualitative_selection.json", {"rule": plan["qualitative_rule"], "examples": selected})
    qualitative_grid(out, selected)
    if args.scratch:
        write_json(args.output / "status.json", {"status": "publishing", "prompts": len(plan["cases"]),
                                                 "timed_calls": len(records)})
        publish_scratch(out, args.output)
        out = args.output
    write_json(out / "status.json", {"status": "complete", "prompts": len(plan["cases"]), "timed_calls": len(records),
                                     "gpu_uuid": read_json(out / "environment.json")["cuda_visible_devices"]})
    print(f"Completed final artifacts in {out}", flush=True)


if __name__ == "__main__":
    main()
