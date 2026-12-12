import argparse
import json
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_quality(metrics, output):
    from matplotlib.font_manager import FontProperties

    font = FontProperties(fname="/System/Library/Fonts/STHeiti Medium.ttc")
    plt.rcParams.update({"font.family": font.get_name(), "axes.unicode_minus": False, "font.size": 10})
    records = metrics["records"]
    categories = sorted({record["category"] for record in records})
    means = [metrics["summary"][category]["clip_delta"]["mean"] for category in categories]
    intervals = np.array([metrics["summary"][category]["clip_delta"]["ci95"] for category in categories]).T
    delta = np.array([record["clip_delta"] for record in records])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    axes[0].errorbar(
        means,
        range(len(categories)),
        xerr=[np.array(means) - intervals[0], intervals[1] - means],
        fmt="o",
        capsize=3,
        color="#206a94",
    )
    axes[0].set_yticks(range(len(categories)), categories)
    axes[0].axvline(0, color="gray", lw=1)
    axes[0].set(
        xlabel="CLIP 差值：DiRotQ − FP16", title="哪些内容更容易受影响？\n每类 20 张，误差线为 95% 配对 bootstrap CI"
    )
    axes[1].step(np.sort(delta), np.arange(1, len(delta) + 1) / len(delta), where="post", color="#206a94")
    axes[1].axvline(0, color="gray", lw=1)
    axes[1].set(
        xlabel="单张图片的 CLIP 差值",
        ylabel="累计样本比例",
        ylim=(0, 1.02),
        title=f"变化集中在少数样本还是普遍发生？\n{(delta < 0).sum()}/{len(delta)} 张 CLIP 分数降低",
    )
    axes[2].scatter([record["lpips"] for record in records], delta, s=16, alpha=0.55, color="#206a94")
    axes[2].axhline(0, color="gray", lw=1)
    axes[2].set(
        xlabel="LPIPS：与 FP16 的感知差异",
        ylabel="CLIP 差值",
        title="图片变了，文本匹配是否也变差？\n每个点对应同提示词、同种子的一对图",
    )
    for ax in axes:
        ax.grid(alpha=0.18)
    overall = metrics["summary"]["all"]["clip_delta"]
    fig.suptitle(
        f"DiRotQ 200 图筛查：平均 CLIP 差值 {overall['mean']:+.3f}，95% CI [{overall['ci95'][0]:+.3f}, {overall['ci95'][1]:+.3f}]\n"
        "当前为模拟量化；相似度不等于画质，尚未完成非劣性与真实部署验证",
        fontsize=13,
    )
    for extension in ["png", "pdf"]:
        fig.savefig(output / f"quality_screening.{extension}", dpi=180)
    plt.close(fig)


def plot_native(benchmark, output):
    from matplotlib.font_manager import FontProperties

    font = FontProperties(fname="/System/Library/Fonts/STHeiti Medium.ttc")
    plt.rcParams.update({"font.family": font.get_name(), "axes.unicode_minus": False, "font.size": 10})
    layers = benchmark["layers"]
    labels = ["注意力 Q 投影", "注意力输出投影", "FFN 升维投影"]
    methods = {
        "fp16_linear": "FP16",
        "fake_quant_layer": "模拟量化",
        "native_complete_layer": "完整 INT4 层（融合打包）",
        "native_unfused_layer": "完整 INT4 层（分散打包）",
        "native_gemm_only": "仅 INT4 GEMM",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    x = np.arange(len(layers))
    for index, (key, label) in enumerate(methods.items()):
        values = [layer["timings"][key]["wall_ms"]["median"] for layer in layers]
        bars = axes[0].bar(x + (index - 2) * 0.16, values, width=0.16, label=label)
        axes[0].bar_label(bars, fmt="%.2f", fontsize=8)
    axes[0].set_xticks(x, labels)
    axes[0].set_yscale("log")
    axes[0].set(ylabel="单层延迟 / 毫秒（对数轴）", title="各执行路径的实际耗时")
    axes[0].legend(fontsize=9, loc="upper left")
    axes[0].set_ylim(top=max(layer["timings"][key]["wall_ms"]["median"] for layer in layers for key in methods) * 2.8)
    speedups = [layer["complete_layer_speedup"] for layer in layers]
    bars = axes[1].bar(x, speedups, color=["#bb5e47" if value < 1 else "#206a94" for value in speedups])
    intervals = np.array([layer["complete_layer_speedup_ci95"] for layer in layers]).T
    axes[1].errorbar(
        x,
        speedups,
        yerr=[np.array(speedups) - intervals[0], intervals[1] - speedups],
        fmt="none",
        color="black",
        capsize=3,
    )
    axes[1].bar_label(bars, fmt="%.2f×")
    axes[1].axhline(1, color="gray", linestyle="--")
    axes[1].set_xticks(x, labels)
    axes[1].set(ylabel="FP16 延迟 ÷ 完整 INT4 层延迟", title="计入旋转、量化、打包和高精度分支\n高于 1 才是完整层加速")
    for ax in axes:
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    fig.suptitle(
        "A100：固定 GPTQ 整数码的真实 INT4 单层测试\n10 次预热、30 次随机交错测量；这不是整条生成流水线的加速比",
        fontsize=13,
    )
    for extension in ["png", "pdf"]:
        fig.savefig(output / f"native_kernel_feasibility.{extension}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path)
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text())
    if metrics["status"] != "complete":
        raise ValueError("Only completed evaluations can be plotted")
    args.output.mkdir(parents=True, exist_ok=True)
    plot_quality(metrics, args.output)
    if args.benchmark:
        benchmark = json.loads(args.benchmark.read_text())
        if benchmark["status"] != "complete":
            raise ValueError("Only completed native benchmarks can be plotted")
        plot_native(benchmark, args.output)
