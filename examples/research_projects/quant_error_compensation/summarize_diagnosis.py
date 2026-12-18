import argparse
import csv
import json
from pathlib import Path

from protocol import digest, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("outputs/perf_diagnosis_20261118"))
    parser.add_argument("--report", type=Path, default=Path("PERFORMANCE_DIAGNOSIS.md"))
    args = parser.parse_args()
    data = {}
    audit = {}
    for group in ("A", "B"):
        p = args.input / group
        meta = json.loads((p / "metadata.json").read_text())
        if meta["status"] != "complete":
            raise ValueError(f"Incomplete diagnostic: {group}")
        rows = json.loads((p / "all_measurements.json").read_text())
        assert len(rows) == 30
        assert all(r["gpu_process_count_before"] == r["gpu_process_count_after"] == 1 for r in rows)
        assert not any(r["compiler_delta"] for r in rows), (
            "A timed call compiled a new graph; inspect before interpreting"
        )
        source_hashes = {f.name: digest(f) for f in (p / "source").iterdir()}
        data[group] = {
            "metadata": meta,
            "rows": rows,
            "summary": json.loads((p / "summary.json").read_text()),
            "profile": json.loads((p / "component_profile.json").read_text()),
        }
        audit[group] = {
            "status": "complete",
            "timed_calls": len(rows),
            "source_sha256": source_hashes,
            "all_timed_compiler_deltas_empty": True,
            "all_process_guards_single": True,
        }
    assert data["A"]["metadata"]["config"] == data["B"]["metadata"]["config"]
    assert audit["A"]["source_sha256"] == audit["B"]["source_sha256"]
    for field in ("gpu_uuid", "versions", "compiler", "thread_env"):
        assert data["A"]["metadata"]["environment"][field] == data["B"]["metadata"]["environment"][field]

    batch_rows = []
    for batch in (1, 2, 4):
        a, b = [data[g]["summary"][f"e2e_bs{batch}"] for g in ("A", "B")]
        for group, s in (("A", a), ("B", b)):
            batch_rows.append(
                {
                    "group": group,
                    **s,
                    "matched_batch_speedup": 1.0
                    if group == "A"
                    else a["batch_latency_mean_s"] / b["batch_latency_mean_s"],
                }
            )
    component_rows, tail_rows = [], []
    for group in ("A", "B"):
        for component in ("text_encode", "transformer", "vae_decode", "other"):
            component_rows.append({"group": group, "component": component, **data[group]["profile"][component]})
        for row in data[group]["rows"]:
            if row["label"] == "tail_replay":
                old = row["details"]
                tail_rows.append(
                    {
                        "group": group,
                        "source_record_index": old["source_record_index"],
                        "id": old["id"],
                        "seed": old["seed"],
                        "source_repeat": old["repeat"],
                        "kind": old["kind"],
                        "historical_fp8_s": old["latency_s"],
                        "replay_s": row["wall_s"],
                        "cpu_process_s": row["cpu_process_s"],
                        "gc_seconds": row["gc_seconds"],
                        "major_faults": row["major_faults"],
                        "minor_faults": row["minor_faults"],
                    }
                )
    control_rows = []
    for group in ("A", "B"):
        p = args.input / "profile_control" / group
        if (p / "summary.json").exists():
            s = json.loads((p / "summary.json").read_text())
            control_rows.append(
                {
                    "group": group,
                    "before_s": s["before_profile"]["batch_latency_mean_s"],
                    "after_s": s["after_profile"]["batch_latency_mean_s"],
                    "change_percent": (
                        s["after_profile"]["batch_latency_mean_s"] / s["before_profile"]["batch_latency_mean_s"] - 1
                    )
                    * 100,
                }
            )
    for filename, rows in (
        ("batch_results.csv", batch_rows),
        ("component_profile.csv", component_rows),
        ("tail_replay.csv", tail_rows),
        ("profiling_control.csv", control_rows),
    ):
        if rows:
            with (args.input / filename).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    write_json(args.input / "diagnostic_audit.json", audit)

    a, b = data["A"], data["B"]
    ta, tb = a["profile"]["transformer"], b["profile"]["transformer"]
    lines = [
        "# SD3 FP8 小规模性能诊断（2026-11-18）",
        "",
        "三项诊断及一组 profiling 前后对照已实际完成。仅使用物理 GPU 5，一张 H100；没有重跑正式400样本，没有实现C/D或少步采样算法。",
        "",
        "## 1. 组件耗时：主要工作仍在 Transformer 内",
        "",
        "原生 profiler 在计时试验全部完成后单独运行，下面是 GPU kernel 时间区间的并集，单位ms；不包括设备空洞、memcpy和CPU耗时。",
        "",
        "| 组件 | FP16 GPU busy ms | FP8 GPU busy ms |",
        "|---|---:|---:|",
    ]
    for name in ("text_encode", "transformer", "vae_decode", "other"):
        lines.append(f"| {name} | {a['profile'][name]['gpu_busy_ms']:.3f} | {b['profile'][name]['gpu_busy_ms']:.3f} |")
    frac = ta["gpu_busy_ms"] / sum(
        a["profile"][k]["gpu_busy_ms"] for k in ("text_encode", "transformer", "vae_decode", "other")
    )
    non_a = ta["gpu_busy_ms"] - ta["observed_aten_gemm_gpu_busy_ms"]
    non_b = tb["gpu_busy_ms"] - tb["observed_aten_gemm_gpu_busy_ms"]
    lines += [
        "",
        f"FP16 中 Transformer 占约 {frac * 100:.1f}% 的已观测 GPU busy 时间。文本编码器和 VAE 并非主要计算占比。",
        f"Transformer 的可观测 ATen GEMM 直接关联 GPU 核时间从 {ta['observed_aten_gemm_gpu_busy_ms']:.3f} ms 降到 {tb['observed_aten_gemm_gpu_busy_ms']:.3f} ms（约 {ta['observed_aten_gemm_gpu_busy_ms'] / tb['observed_aten_gemm_gpu_busy_ms']:.2f}×）。",
        f"但该组件其余 GPU 核时间从 {non_a:.3f} ms 增到 {non_b:.3f} ms，净 GPU busy 时间仅下降 {(1 - tb['gpu_busy_ms'] / ta['gpu_busy_ms']) * 100:.2f}%。",
        f"Transformer kernel 数量为 {ta['kernel_count']}→{tb['kernel_count']}；FP8 名称含缩放/转换线索的融合核约 {tb['quantization_named_fused_kernel_busy_ms']:.3f} ms。融合核还可包含归一化/激活，这不是纯量化成本，不能把它全算作额外开销。",
        "",
        "通过现有API独立同步测得的组件探针（mean±std, s, n=3）：",
        "",
        "| 独立探针 | FP16 | FP8 |",
        "|---|---:|---:|",
    ]
    for name in ("text_encode", "cached_embedding_denoise_loop", "vae_decode"):
        x, y = a["summary"][name], b["summary"][name]
        lines.append(
            f"| {name} | {x['batch_latency_mean_s']:.6f} ± {x['batch_latency_std_s']:.6f} | {y['batch_latency_mean_s']:.6f} ± {y['batch_latency_std_s']:.6f} |"
        )
    lines += [
        "",
        "cached_embedding_denoise_loop 包含28步Transformer、guidance、scheduler及准备开销，不含文本编码与VAE。这些是分开的探针，不能精确加和解释最早那组端到端时间。profile在Batch2/4编译之后采集，其编译变体也可能与最初Batch1不同。",
        "",
        "## 2. 十条历史长尾复现",
        "",
        "历史取证：10条慢记录位于零基索引517及649–657。相同prompt/seed、相同输出hash存在相邻快慢交替，例如parti_1060/42的r0约1.405s、r1约9.069s；parti_0988/2026的r0约17.614s、r1约1.428s。不能说文本内容必然致慢。",
        "",
        "本次按原顺序重放全部10条慢记录及正常对照516、658；A/B各12次：",
        "",
        "| 精度 | 重放 min–max(s) | >5s次数 | 计时内新增编译 |",
        "|---|---:|---:|---:|",
    ]
    for group in ("A", "B"):
        rows = [r for r in data[group]["rows"] if r["label"] == "tail_replay"]
        lines.append(
            f"| {group} | {min(r['wall_s'] for r in rows):.6f}–{max(r['wall_s'] for r in rows):.6f} | {sum(r['wall_s'] > 5 for r in rows)} | {sum(bool(r['compiler_delta']) for r in rows)} |"
        )
    lines += [
        "",
        "本次没有复现长尾。计时调用的Dynamo计数没有变化；GC仅亚毫秒级，遥测未观察到第二个compute process。只能描述本次重放，不能据此排除历史重编译、调度或系统停顿。旧日志没有慢调用对应的编译计数/调用内遥测，历史精确原因仍未确定。",
        "",
        "## 3. Batch Size 1/2/4",
        "",
        "固定4条校准prompt，使用相同前缀组成batch，种子42/43/44/45。每个batch、每种精度预热2次，计时3次。均为1024×1024、28步、guidance7，完整生成到PIL。",
        "",
        "| Batch | FP16整批 mean±std(s) | FP8整批 mean±std(s) | 同batch Speedup | FP16/FP8 images/s |",
        "|---|---:|---:|---:|---:|",
    ]
    for batch in (1, 2, 4):
        x, y = a["summary"][f"e2e_bs{batch}"], b["summary"][f"e2e_bs{batch}"]
        lines.append(
            f"| {batch} | {x['batch_latency_mean_s']:.6f} ± {x['batch_latency_std_s']:.6f} | {y['batch_latency_mean_s']:.6f} ± {y['batch_latency_std_s']:.6f} | {x['batch_latency_mean_s'] / y['batch_latency_mean_s']:.4f}× | {x['images_per_second']:.4f} / {y['images_per_second']:.4f} |"
        )
    lines += [
        "",
        "这组小样本出现约8%–9%的正常端到端收益；扩大batch没有带来FP8相对FP16的大幅额外收益。Batch4的秒/图是吞吐摊销，不是单个请求延迟。每项n=3，p95就是三个观测的最大值，不代表总体尾部分位数。",
        "",
        "## 补充：profiling前后对照",
        "",
        "相同进程、同一固定校准输入，先预热，再计时3次，执行一次原生profiling并清理，再计时3次。",
        "",
        "| 精度 | profiling前(s) | profiling后(s) | 前后变化 |",
        "|---|---:|---:|---:|",
    ]
    for row in control_rows:
        lines.append(
            f"| {row['group']} | {row['before_s']:.6f} | {row['after_s']:.6f} | {row['change_percent']:+.2f}% |"
        )
    lines += [
        "",
        "该对照未出现十几秒停顿；没有计时内新增编译，前后图片hash一致。固定先后顺序、n=3，只能说观察到小幅变化，不能把它确认为历史长尾原因。后续性能诊断把profile单独置于计时后，减少观察者干扰。",
        "",
        "## 决策边界",
        "",
        "正式集0.904774×及所有异常记录保持原样。新的校准小样本不替换正式结果。它提供了保留A路线的候选收益，但尚未证明跨输入、长时间稳定加速；补偿方法的开销余量约为百毫秒/图量级。当前不进入C/D。先解决/复核长尾与稳定收益，达不到门槛再另行设计少步路线；本轮没有运行14步方案。",
        "",
        "当前证据主要指向Transformer内部：非GEMM成本抵消了大部分GEMM收益，文本/VAE只构成次要上限。",
        "",
        "## 文件与复现",
        "",
        "本轮新增：diagnose.py、diagnostic_protocol.py、diagnose.sh、profile_control.py、summarize_diagnosis.py、tests/test_diagnostics.py、DIAGNOSIS_PLAN.md及本报告；更新README和结果入口。核心Pipeline/Scheduler及正式实验原始结果未修改。",
        "",
        f"产物目录：`{args.input}`。包含batch_results.csv、component_profile.csv、tail_replay.csv、profiling_control.csv、diagnostic_audit.json、各组原始JSONL、GPU遥测、native trace和源码快照。仅保存6张batch示例图片。",
        "",
        "```bash",
        "source env.sh",
        "bash diagnose.sh outputs/my_new_diagnosis",
        "python profile_control.py --group A --output outputs/my_new_diagnosis/profile_control/A",
        "python profile_control.py --group B --output outputs/my_new_diagnosis/profile_control/B",
        "python summarize_diagnosis.py --input outputs/my_new_diagnosis --report my_report.md",
        "```",
        "",
        "CPU/GPU annotation重复计数在离线后处理中修复，有红绿回归测试；原始trace与计时未改变，旧汇总以component_profile_v1_before_cpu_annotation_fix.json保留，postprocess_audit.json记录新源码与trace哈希。",
        "",
        "参考：NVIDIA区分包含缩放/转换的实际成本与预量化GEMM吞吐；这里不能把训练基准数值直接当作TorchAO SD3推理结果。[NVIDIA GEMM说明](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/speedups.html)。",
        "参考仓库的主要模型、BF16参考精度、rowwise方案、融合及max-autotune选项与本实验不同，其加速数值不直接迁移。[diffusers-torchao](https://github.com/sayakpaul/diffusers-torchao)。",
        "",
    ]
    args.report.write_text("\n".join(lines))
    print(f"Wrote {args.report} and diagnostic CSVs")


if __name__ == "__main__":
    main()
