"""Write the validation-only comparison from completed measured tables."""

import argparse
import csv
import json
from pathlib import Path


CONTROLS = {
    "compiled_s28_shift3",
    "stock_s20_shift4",
    "stock_s16_shift3",
    "stock_s10_shift4",
    "stock_s8_shift5",
}


def render(out):
    summary = out / "validation_summary.csv"
    with summary.open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(int(r["count"]) != 120 or int(r["cases"]) != 120 for r in rows):
        raise ValueError("Need complete, paired 120-prompt validation")
    control = next(r for r in rows if r["name"] == "compiled_s28_shift3")
    hps28 = float(control["hpsv2_1"])
    choices = json.loads((out / "matched_controls.json").read_text())
    paired = {r["candidate"]: r for r in choices}
    lines = [
        "# SD3 Medium 120-prompt validation",
        "",
        "All listed timings were measured on one H100 in the new validation run. Speedup uses the fixed",
        "1388.119 ms Phase 1 compiled reference. Quality differences use the new same-batch 28-step row.",
        "",
        "| Configuration | ms | Speedup | CLIPScore | HPSv2.1 | HPS change | Subset FID | LPIPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["family"] == "stock" and r["name"] not in CONTROLS:
            continue
        hps = float(r["hpsv2_1"])
        lines.append(
            f"| {r['name']} | {float(r['mean_ms']):.2f} | {float(r['speedup_vs_1388ms']):.3f}× | "
            f"{float(r['clipscore']):.3f} | {hps:.5f} | {(hps / hps28 - 1) * 100:+.2f}% | "
            f"{float(r['fid_subset']):.2f} | {float(r['lpips_vs_reference']):.4f} |"
        )
    lines.extend(["", "## Matched-latency tests", ""])
    eligible = []
    for row in rows:
        name = row["name"]
        if name not in paired:
            continue
        result = paired[name]
        hps = result["hpsv2_1"]
        clip = result["clipscore"]
        lines.append(
            f"- {name} vs {result['control']}: latency gap {result['latency_gap_ms']:+.1f} ms, "
            f"HPS change {hps['delta']:+.5f} (paired 95% interval {hps['paired_ci95']}), "
            f"CLIP change {clip['delta']:+.3f}, FID change {result['fid_delta']:+.2f}. "
            f"Clear match win under the screen rule: {result['clear_win']}."
        )
        if result["clear_win"]:
            eligible.append(row)
    lines.extend(["", "## Suggested frozen configurations", ""])
    recommendations = []
    for label, lo, hi in (("Balanced", 600, 700), ("Fast", 500, 580)):
        tier = [r for r in eligible if lo <= float(r["mean_ms"]) <= hi]
        if tier:
            selected = max(tier, key=lambda r: (float(r["hpsv2_1"]), float(r["clipscore"])))
            recommendations.append(selected["name"])
            lines.append(f"- {label}: {selected['name']}.")
        else:
            lines.append(f"- {label}: no clear matched-latency winner in {lo}–{hi} ms.")
    backups = [r for r in rows if r["family"] != "stock" and r["name"] not in recommendations]
    backups.sort(
        key=lambda r: (
            not paired.get(r["name"], {}).get("clear_win", False),
            -float(r["hpsv2_1"]),
            float(r["mean_ms"]),
        )
    )
    for r in backups[: max(0, 2 - len(recommendations))]:
        lines.append(f"- Exploratory fallback: {r['name']}.")
    lines.extend(["", "The held-out test has not been run.", ""])
    (out / "RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
