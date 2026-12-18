"""Render the measured FP16 results without requiring a GPU."""

import json
from collections import defaultdict
from pathlib import Path

from report import frontier, plt


def render(output):
    output = Path(output)
    meta = json.loads((output / "metadata.json").read_text())
    lines = [
        "# SDXL-Turbo FP16 few-step results",
        "",
        f"GPU {meta['gpu_uuid']} · {meta['status']} · {meta['gpu_session_seconds'] / 3600:.4f} GPU hours",
        "",
        meta["timing"],
        "",
    ]
    sessions = [meta]
    prior = meta.get("previous")
    while prior:
        current = json.loads((Path(prior) / "metadata.json").read_text())
        sessions.append(current)
        prior = current.get("previous")
    measured_hours = (
        sum(s["gpu_session_seconds"] + s.get("generation_gpu_session_seconds", 0) for s in sessions) / 3600
    )
    if meta.get("scoring_gpu_uuid"):
        generation_hours = meta["generation_gpu_session_seconds"] / 3600
        lines[2] = f"Generation GPU {meta['gpu_uuid']} · {generation_hours:.4f} GPU hours"
        lines[3:3] = [
            f"Scoring GPU {meta['scoring_gpu_uuid']} · {meta['status']} · {meta['gpu_session_seconds'] / 3600:.4f} GPU hours"
        ]

    def interrupted_seconds(session):
        if session.get("calibration_source"):
            source = Path(session["calibration_source"]) / "metadata.json"
            return json.loads(source.read_text())["gpu_session_seconds"] + session.get(
                "additional_attempt_gpu_seconds", 0
            )
        return session.get("previous_attempt_gpu_seconds", 0)

    interrupted_hours = sum(interrupted_seconds(s) for s in sessions) / 3600
    lines.extend([f"Completed and current sessions total {measured_hours:.4f} GPU hours.", ""])
    if interrupted_hours:
        lines.extend([f"Earlier interrupted attempt used approximately {interrupted_hours:.4f} GPU hours.", ""])
    if meta.get("estimated_test_generation_seconds"):
        hours = meta["estimated_test_generation_seconds"] / 3600
        lines.extend([f"Validation projected {hours:.3f} GPU hours inside timed held-out generation calls.", ""])
    search = output / "search.jsonl"
    if search.exists():
        arms = defaultdict(list)
        for line in search.open():
            row = json.loads(line)
            arms[row["method"]].append(row)
        lines.extend(
            [
                "## Calibration",
                "",
                "| Arm | Trials | ΔJAQ | ΔCLIP | ΔHPSv2.1 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for name, trials in arms.items():
            neutral = trials[0]
            best = max(trials, key=lambda r: r["jaq"])
            lines.append(
                f"| {name} | {len(trials)} | {best['jaq'] - neutral['jaq']:+.5f} | "
                f"{best['clipscore'] - neutral['clipscore']:+.3f} | {best['hpsv2_1'] - neutral['hpsv2_1']:+.5f} |"
            )
        lines.append("")
    frozen = output / "selection.json"
    if frozen.exists():
        selection = json.loads(frozen.read_text())
        lines.extend(["## Frozen shortlist", ""])
        for steps, row in selection["within_steps"].items():
            lines.append(f"- {steps} calls, {row['selected']}")
        lines.append("")
    for split in ("smoke", "validation", "methods", "test"):
        path = output / split
        if not (path / "summary.json").is_file():
            continue
        rows = json.loads((path / "summary.json").read_text())
        lines.extend(
            [
                f"## {split}",
                "",
                "| Method | UNet calls | CLIP ↑ | HPSv2.1 ↑ | Subset FID ↓ | LPIPS ↓ | Mean / median / p95 ms | Speedup | Images/s | Peak MiB |",
                "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
            ]
        )
        for name, r in rows.items():
            fid = f"{r['fid_subset']:.2f}" if "fid_subset" in r else "—"
            lines.append(
                f"| {name} | {r['steps']} | {r['clipscore']:.3f} | {r['hpsv2_1']:.5f} | {fid} | "
                f"{r['lpips_vs_fp16_4']:.4f} | {r['mean_s'] * 1000:.2f} / {r['median_s'] * 1000:.2f} / "
                f"{r['p95_s'] * 1000:.2f} | {r['speedup']:.3f}× | {r['images_per_s']:.2f} | "
                f"{r['peak_combined_mib']:.0f} |"
            )
        lines.extend(
            [
                "",
                "FID uses the reference JPEGs for the named subset. Peak is PyTorch allocated memory during a full generation with the single resident pipeline.",
                "",
            ]
        )
        for name, r in rows.items():
            ref = f"fp16_{r['steps']}"
            if ref in rows and ref != name:
                b = rows[ref]
                fid = f", ΔFID {r['fid_subset'] - b['fid_subset']:+.2f}" if "fid_subset" in r else ""
                lines.append(
                    f"- {name} vs {ref} had ΔCLIP {r['clipscore'] - b['clipscore']:+.3f}, "
                    f"ΔHPS {r['hpsv2_1'] - b['hpsv2_1']:+.5f}{fid}, latency ratio {b['mean_s'] / r['mean_s']:.3f}×."
                )
        lines.append("")
        fig, axs = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
        for ax, metric, label, up in zip(
            axs,
            ("clipscore", "hpsv2_1", "fid_subset"),
            ("CLIPScore ↑", "HPSv2.1 ↑", "Subset FID ↓"),
            (True, True, False),
        ):
            measured = {name: r for name, r in rows.items() if metric in r}
            if not measured:
                ax.set_axis_off()
                continue
            for name, r in measured.items():
                ax.scatter(r["mean_s"] * 1e3, r[metric], label=name, s=28)
            names = frontier(measured, metric, up)
            ax.plot([measured[n]["mean_s"] * 1e3 for n in names], [measured[n][metric] for n in names], color="0.3")
            ax.set(xlabel="End-to-end latency (ms)", ylabel=label)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=6)
        fig.savefig(path / "pareto.png", dpi=175)
        plt.close(fig)
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys

    render(Path(sys.argv[1]))
