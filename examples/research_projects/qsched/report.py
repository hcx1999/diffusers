"""Summarize measured end-to-end results and export the observed Pareto front."""

import argparse
import json
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt


def frontier(rows, metric, maximize):
    sign = 1 if maximize else -1
    points = sorted(((r["mean_s"], sign * r[metric], name) for name, r in rows.items()))
    best = -float("inf")
    selected = []
    for latency, value, name in points:
        if value > best and not any(x[0] == latency and x[1] > value for x in points):
            selected.append(name)
            best = value
    return selected


def render(run):
    info = json.loads((run / "metadata.json").read_text())
    lines = [
        "# Q-Sched SDXL-Turbo experiment",
        "",
        f"Run state `{info['status']}`.",
        f"Elapsed GPU session {info.get('gpu_session_seconds', 0) / 3600:.4f} hours on `{info['gpu_uuid']}`.",
        "",
    ]
    backends = run / "backend_selection.json"
    if backends.is_file():
        lines.extend(
            [
                "## Backend checks",
                "",
                "| Backend | 4-step speedup | 2-step vs 4-step FP16 | CUDA proof or failure |",
                "|---|---:|---:|---|",
            ]
        )
        for name, row in json.loads(backends.read_text()).items():
            if "error" in row:
                reason = row["error"].replace("\n", " ").replace("|", "\\|")
                lines.append(f"| {name} | — | — | {reason} |")
            else:
                lines.append(
                    f"| {name} | {row['speedup']:.3f}× | {row['two_step_speedup_vs_fp16_4']:.3f}× | "
                    f"CUDA proof {row['verified']}, timed compiler changes {row['timed_compile_changes']} |"
                )
        lines.append("")
    for stage in ("smoke", "validation", "test"):
        p = run / stage / "summary.json"
        if not p.is_file():
            continue
        rows = json.loads(p.read_text())
        if stage == "validation" and info.get("validation_source"):
            lines.extend(
                [
                    f"Validation was measured on `{info['validation_gpu_uuid']}`.",
                    f"Validation source `{info['validation_source']}`.",
                    "",
                ]
            )
        lines.extend(
            [
                f"## {stage}",
                "",
                "| Method | Precision | UNet calls | FID subset ↓ | CLIPScore ↑ | JAQ ↑ | LPIPS ↓ | Mean / median / p95 ms | Speedup | Images/s | Peak MiB |",
                "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
            ]
        )
        for name, r in rows.items():
            fid = f"{r['fid_subset']:.2f}" if "fid_subset" in r else "—"
            peak = r.get("peak_standalone_mib")
            peak = f"{peak:.0f}" if peak is not None else "—"
            lines.append(
                f"| {name} | {r['precision']} | {r['steps']} | {fid} | {r['clipscore']:.3f} | "
                f"{r['jaq']:.4f} | {r['lpips_vs_fp16_4']:.4f} | "
                f"{1000 * r['mean_s']:.2f} / {1000 * r['median_s']:.2f} / {1000 * r['p95_s']:.2f} | "
                f"{r['speedup']:.3f}× | {r['images_per_s']:.2f} | {peak} |"
            )
        lines.extend(
            ["", "FID uses the selected MJHQ reference subset. Full benchmark FID is a separate measurement.", ""]
        )
        comparisons = []
        for name, r in rows.items():
            baseline = f"qsched_{r['steps']}"
            if baseline in rows and name not in (baseline, "fp16_4") and not name.startswith("quant_"):
                ref = rows[baseline]
                comparisons.append(
                    f"- {name} vs {baseline} had ΔCLIP {r['clipscore'] - ref['clipscore']:+.3f}, "
                    f"ΔJAQ {r['jaq'] - ref['jaq']:+.4f}, latency ratio {ref['mean_s'] / r['mean_s']:.3f}×."
                )
        if comparisons:
            lines.extend(comparisons + [""])
        if stage == "test":
            fastest = min(rows, key=lambda name: rows[name]["mean_s"])
            best_jaq = max(rows, key=lambda name: rows[name]["jaq"])
            lines.extend(
                [
                    f"Fastest measured method: `{fastest}`. Highest mean JAQ: `{best_jaq}`.",
                    "Schedules and coefficients for each method are in `parameters.json`.",
                    "",
                ]
            )
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        for ax, metric, up, label in zip(
            axes, ("clipscore", "fid_subset"), (True, False), ("CLIPScore ↑", "FID subset ↓")
        ):
            subset = {name: r for name, r in rows.items() if r.get(metric) is not None}
            if not subset:
                ax.set_axis_off()
                continue
            for name, r in subset.items():
                ax.scatter(r["mean_s"] * 1000, r[metric], s=29, label=name)
            names = frontier(subset, metric, up)
            ax.plot([subset[k]["mean_s"] * 1000 for k in names], [subset[k][metric] for k in names], color="0.35")
            ax.set(xlabel="End-to-end latency (ms) ↓", ylabel=label)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)
        fig.savefig(run / stage / "pareto.png", dpi=180)
        plt.close(fig)
    (run / "RESULTS.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    render(parser.parse_args().run)


if __name__ == "__main__":
    main()
