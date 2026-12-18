"""Summarize measured compatibility and a same-clock CFG pruning estimate."""

import csv
import json
from pathlib import Path

from sd3_runtime import cutoff_bound, write_csv


def read_if_present(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def mean_component(profiles, mode, component):
    values = [float(p["elapsed_ms"]) for p in profiles if p["mode"] == mode and p["component"] == component]
    return sum(values) / len(values) if values else None


def display(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def write_probe_report(out, baseline, profiles, source=None):
    out = Path(out)
    if profiles is None:
        path = Path(source) / "profiling_breakdown.csv"
        with path.open(newline="") as f:
            profiles = list(csv.DictReader(f))
    bs = read_if_present(out / "transformer_probes.json")
    compat = read_if_present(out / "interface_probes.json")
    lines = [
        "# SD3 Phase 0.5 可行性探针",
        "",
        "## 28 步原始基线",
        "",
        "| 模式 | 平均 ms | 中位 ms | P95 ms | 峰值 MiB | 计时区间编译变化 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in baseline:
        lines.append(
            f"| {row['mode']} | {row['mean_ms']:.3f} | {row['median_ms']:.3f} | {row['p95_ms']:.3f} | "
            f"{row['peak_mib']:.1f} | {row['timed_compile_changes']} |"
        )
    lines.extend(
        [
            "",
            "## Transformer BS1 / BS2",
            "",
            "独立 forward 使用真实 1024² 管线首步张量。墙钟时间和 CUDA stream 区间分别记录。",
            "",
            "| 模式 | 状态 | 实测数 | 平均墙钟 ms | 中位 ms | P95 ms | 平均 stream ms | 峰值 MiB |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    variants = bs.get("variants", {})
    table = []
    for name, result in variants.items():
        stats = result.get("statistics", {})
        peak = stats.get("peak_mib", stats.get("peak_gpu_mib"))
        row = {
            "mode": name,
            "status": result.get("status"),
            "calls": stats.get("n"),
            "mean_ms": stats.get("forward_mean_s", 0) * 1000 if stats else None,
            "median_ms": stats.get("forward_median_s", 0) * 1000 if stats else None,
            "p95_ms": stats["forward_p95_s"] * 1000 if "forward_p95_s" in stats else stats.get("p95_ms"),
            "cuda_mean_ms": stats.get("cuda_mean_ms"),
            "peak_mib": peak,
        }
        table.append(row)
        lines.append(
            f"| {name} | {row['status']} | {row['calls'] or '—'} | {display(row['mean_ms'])} | "
            f"{display(row['median_ms'])} | {display(row['p95_ms'])} | {display(row['cuda_mean_ms'])} | "
            f"{display(peak, 1)} |"
        )
    if table:
        write_csv(out / "transformer_bs_latency.csv", table)
    else:
        lines.extend(["", "独立 BS 测量尚未写入。"])

    estimates = []
    for mode in ("eager", "compiled"):
        t1, t2 = (
            variants.get(f"{mode}_transformer_bs{n}", {}).get("statistics", {}).get("cuda_mean_ms") for n in (1, 2)
        )
        whole = mean_component(profiles, mode, "pipeline_stream_elapsed")
        transformer = mean_component(profiles, mode, "transformer")
        if None in (t1, t2, whole, transformer):
            continue
        fixed = max(0.0, whole - transformer)
        for full_steps in (0, 14, 16, 18, 20, 22, 24, 28):
            estimates.append(
                {
                    "mode": mode,
                    "steps": 28,
                    "full_cfg_steps": full_steps,
                    "fixed_stream_ms": fixed,
                    "t1_stream_ms": t1,
                    "t2_stream_ms": t2,
                    "bs2_over_bs1": t2 / t1,
                    **cutoff_bound(fixed, t1, t2, 28, full_steps),
                }
            )
    lines.extend(["", "## CFG 剪枝理想估算", ""])
    if estimates:
        write_csv(out / "cfg_cutoff_estimates.csv", estimates)
        lines.extend(
            [
                "用相同 CUDA stream 区间计时口径估计固定开销与逐步成本。当 BS1 比 BS2 更快时，零个完整 CFG 步给出该模型的理想上限。实际收益由完整 Pipeline 测速验证。",
                "",
                "| 模式 | 完整 CFG 步 | BS2 / BS1 | 估算加速 |",
                "|---|---:|---:|---:|",
                *[
                    f"| {r['mode']} | {r['full_cfg_steps']} | {r['bs2_over_bs1']:.3f}× | {r['modeled_speedup']:.3f}× |"
                    for r in estimates
                ],
            ]
        )
    else:
        lines.append("同一计时口径的 BS1 / BS2 样本未齐，暂不计算上限。")

    lines.extend(
        [
            "",
            "## 官方接口检查",
            "",
            f"固定两条提示词。兼容性 smoke 使用 {compat.get('steps', '尚未记录的')} 步。",
            "",
            "| 接口 | Eager 状态 | Compiled 状态 | 重跑 SHA 一致 | 第一个 Prompt 的 FF 与 Q 投影次数 | 说明 |",
            "|---|---|---|---|---:|---|",
        ]
    )
    for name, row in compat.get("methods", {}).items():
        text = str(row.get("error", row.get("reason", ""))).splitlines()[-1:] or [""]
        reason = text[0].replace("|", "/")[:240]
        smokes = row.get("smokes", [])
        counts = smokes[0].get("compute_counts", {}) if smokes else {}
        ff = sum(count for key, count in counts.items() if key.startswith("actual_ff."))
        queries = sum(count for key, count in counts.items() if key.startswith("actual_attention_q."))
        executed = f"{ff} / {queries}" if counts else "—"
        compiled = row.get("compiled_status", "未测")
        if name == "cfg_cutoff":
            compiled = read_if_present(out / "compiled_cfg_cutoff_probes.json").get("status", compiled)
        lines.append(
            f"| {name} | {row.get('status')} | {compiled} | {row.get('prompt0_replay_identical', '—')} | "
            f"{executed} | {reason} |"
        )
    if not compat.get("methods"):
        lines.append("| 全部 | 待运行 | 待运行 | — | — | 暂无 GPU 运行结论 |")
    lines.extend(
        [
            "",
            "各次提示词的实际 Block、FF 和注意力计数，以及形状、编译和动态 CFG 观测，见本目录的原始 JSON。",
            "减步与 shift 是下一阶段强对照。算法的保留决定使用同卡暖机后的端到端延迟和独立验证画质。",
            "",
        ]
    )
    (out / "phase_0_5_report.md").write_text("\n".join(lines))
