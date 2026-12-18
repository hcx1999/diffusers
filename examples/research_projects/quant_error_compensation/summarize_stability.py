"""Audit completed stability processes and render raw CSVs and a result report."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from protocol import digest, write_json
from stability_protocol import summarize_round, timing_stats, validate_warmup


def dump_csv(path, rows, fields=None):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("STABILITY_RESULTS.md"))
    args = parser.parse_args()
    completed, failed = {}, []
    for p in sorted(args.input.glob("round*_attempt*")):
        if not p.is_dir():
            continue
        m = json.loads((p / "metadata.json").read_text())
        if m["status"] != "complete":
            partial_file = p / "records.jsonl"
            partial = (
                [json.loads(line) for line in partial_file.read_text().splitlines()] if partial_file.exists() else []
            )
            failed.append(
                {
                    "directory": str(p),
                    "status": m["status"],
                    "error": m.get("error"),
                    "timed_calls_retained": len(partial),
                    "partial_group_statistics": {
                        g: timing_stats([row["latency_s"] for row in partial if row["group"] == g])
                        for g in ("A", "B")
                        if any(row["group"] == g for row in partial)
                    },
                }
            )
            continue
        if m["round"] in completed:
            raise ValueError("Multiple complete attempts for one round")
        rows = [json.loads(line) for line in (p / "records.jsonl").read_text().splitlines()]
        schedule = json.loads((p / "schedule.json").read_text())
        if digest(p / "schedule.json") != m["schedule_sha256"]:
            raise ValueError("Schedule hash mismatch")
        expected = [
            (pair["case"]["id"], pair["case"]["seed"], group, i, position)
            for i, pair in enumerate(schedule)
            for position, group in enumerate(pair["order"])
        ]
        observed = [(r["id"], r["seed"], r["group"], r["pair_index"], r["position"]) for r in rows]
        if observed != expected or sum(pair["order"] == ["A", "B"] for pair in schedule) != 50:
            raise ValueError("Counterbalanced execution order mismatch")
        prompt_by_id = {case["id"]: case["prompt"] for case in m["cases"]}
        if any(row["prompt"] != prompt_by_id[row["id"]] for row in rows):
            raise ValueError("Prompt text mismatch")
        if m["max_observed_gpu_processes"] != 1 or m["telemetry_errors"]:
            raise ValueError("Incomplete clean GPU observations")
        if any(row["compiler_sha256"] != m["compiler_sha256"] for row in rows):
            raise ValueError("Timed compiler hash differs from runtime snapshot")
        for pair in schedule:
            actual_rows = [row for row in rows if row["id"] == pair["case"]["id"]]
            if any(row["pair_order"] != "".join(pair["order"]) for row in actual_rows):
                raise ValueError("Recorded pair-order label differs from execution")
        for name, sha in m["source_sha256"].items():
            if digest(p / "source" / name) != sha:
                raise ValueError("Source snapshot hash mismatch")
        for g in ("A", "B"):
            warmup = m["warmup_compiler_counters"][g]
            validate_warmup(warmup["before"], warmup["after"], warmup["unimplemented_delta"])
            actual = m["actual_compiler"][g]
            if not actual["dynamo"]["fail_on_recompile_limit_hit"]:
                raise ValueError("Recompile-limit eager fallback was not disabled")
            sha = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
            if sha != m["compiler_sha256"] or actual != m["actual_compiler_after"][g]:
                raise ValueError("Runtime compiler configuration mismatch")
            inventory = json.loads((p / f"{g}_linear_inventory.json").read_text())
            if len(inventory) != 340:
                raise ValueError("SD3 transformer Linear count changed")
            if g == "B" and not all(r["fp8_storage_dtype"] == "torch.float8_e4m3fn" for r in inventory):
                raise ValueError("Expected genuine FP8 weights on every Linear")
            if g == "A" and any(r["fp8_storage_dtype"] for r in inventory):
                raise ValueError("FP16 reference was quantized")
        summary = summarize_round(rows, m["cases"])
        completed[m["round"]] = {"directory": str(p), "metadata": m, "rows": rows, "summary": summary}
    if set(completed) != {1, 2, 3}:
        raise ValueError("Require all three complete independent processes")
    metas = [completed[i]["metadata"] for i in (1, 2, 3)]
    if len({m["pid"] for m in metas}) != 3:
        raise ValueError("Processes are not independent")
    for field in ("cases", "config", "source_sha256", "manifest_sha256", "compiler_sha256", "compile_requested"):
        if any(m[field] != metas[0][field] for m in metas[1:]):
            raise ValueError(f"Cross-process mismatch: {field}")
    for field in ("gpu_uuid", "versions", "torch_cuda", "git_sha", "compiler", "thread_env", "cuda_visible_devices"):
        if any(m["environment"][field] != metas[0]["environment"][field] for m in metas[1:]):
            raise ValueError(f"Cross-process environment mismatch: {field}")
    manifest = json.loads(Path("data/parti_manifest.json").read_text())
    expected_cases = [{**case, "seed": metas[0]["config"]["seeds"][0]} for case in manifest["splits"]["formal"][:100]]
    if metas[0]["cases"] != expected_cases:
        raise ValueError("Expected the predetermined formal subset, not calibration data")
    flat, stats, order_stats, tails = [], [], [], []
    for i, r in sorted(completed.items()):
        for g, s in r["summary"]["groups"].items():
            stats.append({"round": i, "group": g, **s})
        for order in ("AB", "BA"):
            group_stats = {
                g: timing_stats([v["latency_s"] for v in r["rows"] if v["group"] == g and v["pair_order"] == order])
                for g in ("A", "B")
            }
            order_stats.append(
                {
                    "round": i,
                    "pair_order": order,
                    "n_pairs": group_stats["A"]["n"],
                    "A_mean_s": group_stats["A"]["mean_s"],
                    "B_mean_s": group_stats["B"]["mean_s"],
                    "mean_latency_reduction": 1 - group_stats["B"]["mean_s"] / group_stats["A"]["mean_s"],
                }
            )
        for row in r["rows"]:
            flat.append(
                {"round": i, **{k: v for k, v in row.items() if k not in ("compiler_delta", "prompt", "category")}}
            )
            median = r["summary"]["groups"][row["group"]]["median_s"]
            if row["latency_s"] > 5 or row["latency_s"] > 3 * median:
                tails.append(
                    {
                        "round": i,
                        "group": row["group"],
                        "id": row["id"],
                        "seed": row["seed"],
                        "pair_index": row["pair_index"],
                        "latency_s": row["latency_s"],
                        "pair_order": row["pair_order"],
                    }
                )
    passed = all(r["summary"]["passes_project_gate"] for r in completed.values())
    pixel_hashes = {
        i: {(row["id"], row["seed"], row["group"]): row["pixel_sha256"] for row in r["rows"]}
        for i, r in completed.items()
    }
    pixel_matches = {
        f"{a}_vs_{b}": {
            g: sum(value == pixel_hashes[b][key] for key, value in pixel_hashes[a].items() if key[2] == g)
            for g in ("A", "B")
        }
        for a, b in ((1, 2), (1, 3), (2, 3))
    }
    summary = {
        "passes_project_gate": passed,
        "gate_definition": "Each process mean latency reduction >=5%; all tails retained",
        "rounds": {i: r["summary"] for i, r in completed.items()},
        "failed_attempts": failed,
        "pairwise_pixel_identical_cases": pixel_matches,
        "audit": {
            "distinct_processes": 3,
            "paired_prompts_per_process": 100,
            "total_timed_calls": 600,
            "counterbalanced_AB_BA_per_process": [50, 50],
            "actual_compiler_config_equal": True,
            "compiler_sha256": metas[0]["compiler_sha256"],
            "all_timed_compiler_deltas_empty": True,
            "no_observed_gpu_competitor": True,
            "source_snapshots_match": True,
        },
    }
    write_json(args.input / "summary.json", summary)
    dump_csv(args.input / "latency.csv", flat)
    dump_csv(args.input / "round_statistics.csv", stats)
    dump_csv(args.input / "order_statistics.csv", order_stats)
    dump_csv(
        args.input / "tails.csv", tails, ["round", "group", "id", "seed", "pair_index", "latency_s", "pair_order"]
    )
    lines = [
        "# SD3 FP8 跨进程稳定性验证（2026-11-18）",
        "",
        f"项目门槛：每个进程的完整生成平均耗时至少降低5%（Speedup ≥1.05263×），结果：**{'通过' if passed else '未通过'}**。这是项目自定门槛，不是课程硬性要求。",
        "",
        f"单张{metas[0]['environment']['gpu']}（UUID：{metas[0]['environment']['gpu_uuid']}），三个独立Python进程串行执行。固定取已有formal清单前100条Prompt，每条seed42、Batch1；三轮各100个A/B配对，共600次计时。校准数据仅用于预热，未混入测试。每轮独立打乱Prompt顺序，随机安排50组AB和50组BA，以配对方式交替测试。",
        "",
        "1024×1024、28步、guidance7、同一固定SD3 revision和FlowMatchEuler采样器；两组compile mode=default/fullgraph=False，真实TorchAO FP8只量化Transformer。每组预热2次，再交替预热2次。每次使用新CPU随机生成器。",
        "",
        "## 每轮结果",
        "",
        "| 进程轮次/PID | FP16 mean(s) | FP8 mean(s) | Speedup | 耗时降低 | FP8更快配对数 | 达标 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for i, r in sorted(completed.items()):
        s = r["summary"]
        lines.append(
            f"| {i} / {r['metadata']['pid']} | {s['groups']['A']['mean_s']:.6f} | {s['groups']['B']['mean_s']:.6f} | {s['speedup']:.4f}× | {100 * s['mean_latency_reduction']:.2f}% | {s['paired_fp8_faster_count']}/100 | {'是' if s['passes_project_gate'] else '否'} |"
        )
    lines += [
        "",
        "| 轮次/精度 | n | mean ± std(s) | median(s) | p95(s) | max(s) | >5s / >10s / >3×median |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for s in stats:
        lines.append(
            f"| {s['round']}/{s['group']} | {s['n']} | {s['mean_s']:.6f} ± {s['std_s']:.6f} | {s['median_s']:.6f} | {s['p95_s']:.6f} | {s['max_s']:.6f} | {s['over_5s']} / {s['over_10s']} / {s['over_3x_median']} |"
        )
    lines += [
        "",
        "p95使用nearest-rank。所有异常保留在均值中，详细记录在tails.csv；不通过删去慢调用来满足门槛。",
        "",
        "## 先后顺序对照",
        "",
        "| 轮次 | 配对顺序 | 配对数 | FP16 mean(s) | FP8 mean(s) | 耗时降低 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s in order_stats:
        lines.append(
            f"| {s['round']} | {s['pair_order']} | {s['n_pairs']} | {s['A_mean_s']:.6f} | {s['B_mean_s']:.6f} | {100 * s['mean_latency_reduction']:.2f}% |"
        )
    lines += [
        "",
        "## 编译与公平性核验",
        "",
        "核验通过：三个独立PID、相同100条Prompt/种子、实际执行顺序与预存schedule一致；源码快照、软件版本、GPU UUID、采样设置一致。每次调用读取已安装编译包装器的get_compiler_config()，与预热前快照及三轮最终快照比较；398项Inductor配置及Dynamo/精度标志一致，计时内Dynamo编译计数无变化。mode/fullgraph的来源是固定backend.py加载代码，运行时另外核对编译包装器与其实际Inductor配置。",
        "",
        "FP8每轮340个Linear的权重存储均为E4M3，FP16参考无量化权重。本轮按要求未启用profiler，真实FP8算子的原生CUDA证据沿用先前相同后端的验证；本轮不声称采集了新的kernel trace。GPU调用前后进程检查及1Hz遥测未观察到竞争，检查无法保证捕获所有短暂竞争。",
        "",
        "完整生成计时包含文本编码、28步去噪、VAE和PIL返回，计时前后CUDA同步；下载、加载、编译预热、GPU查询、hash、图片保存和日志不计入。两套完整Pipeline同时驻留以支持逐Prompt交替，显存峰值包含两套模型，不能与单模型峰值直接比较。",
        "",
        "## 判断范围",
        "",
        (
            "这100条固定Prompt上的三个进程均达到平均耗时门槛，可以确认该配置在本轮条件下复现了收益。仍不外推为任意输入、持续在线负载或完整正式集均稳定加速。"
            if passed
            else "三个进程未全部达到门槛，当前配置不能作为已经稳定加速的补偿算法基线。保留全部观测，不用合并均值掩盖未通过的轮次。"
        ),
        "历史正式集0.904774×保持原样；本轮无法追溯确定原先长尾原因，也未复测CLIP/LPIPS或开发C/D。",
        f"跨进程像素核验（每组100个同Prompt/seed样本的hash完全相同数量）：{pixel_matches}。固定种子输入已核对，跨进程逐像素确定性不能默认成立；像素hash对微小数值变化也敏感，图像差异幅度尚未评估。本轮验收结论仅覆盖计时稳定性。",
        "",
        f"失败/竞争中止的尝试保留数量：{len(failed)}，详情见summary.json。",
        "",
        "## 修改文件与运行方式",
        "",
        "新增stability.py、stability_protocol.py、stability.sh、summarize_stability.py、tests/test_stability.py、STABILITY_PLAN.md和本报告；更新README入口。核心Pipeline/Scheduler及先前正式结果未修改。",
        "STABILITY_STATUS.md记录等待/最终状态；项目根目录的汇总等待脚本在队列完成后自动执行审计、测试及汇总。GPU6本次使用finish-stability-gpu6-20261118.sh，GPU5队列已取消，GPU5记录未混入本表。",
        "",
        "在examples/research_projects/quant_error_compensation目录使用已有env.sh环境，输出目录须为新名称：",
        "",
        "```bash",
        f"export QEC_GPU_UUID={metas[0]['environment']['cuda_visible_devices']}",
        "source env.sh",
        "bash stability.sh outputs/my_new_stability",
        "python summarize_stability.py --input outputs/my_new_stability --report my_stability_report.md",
        "```",
        "",
        f"本次产物目录：{args.input}。保存每轮原始records.jsonl、schedule、metadata（包含实际编译配置）、源码快照、GPU遥测，以及汇总latency.csv、round_statistics.csv、order_statistics.csv、tails.csv和summary.json。",
        "",
    ]
    args.report.write_text("\n".join(lines))
    print(
        json.dumps(
            {"passes_project_gate": passed, "rounds": {i: r["summary"]["speedup"] for i, r in completed.items()}},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
