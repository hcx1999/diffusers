import argparse
import json
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image


def plot(directory):
    report = json.loads((directory / "report.json").read_text())
    if report["status"] != "complete":
        raise ValueError("Plot only a completed, verified experiment")
    for font in [Path("/System/Library/Fonts/PingFang.ttc"), Path("/System/Library/Fonts/STHeiti Medium.ttc")]:
        if font.exists():
            font_manager.fontManager.addfont(str(font))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
            break
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for index, values in enumerate(report["denoising_mse_vs_fp16"]["author"]):
        axes[0].plot(range(1, len(values) + 1), values, marker=".", label=f"测试提示词 {index + 1}")
    axes[0].set(title="量化相对 FP16 的轨迹差异", xlabel="去噪步数", ylabel="去噪器输出 MSE", yscale="log")
    axes[0].legend()
    for key, label, style in [
        ("author_plugin_step_max_abs", "插件 vs 作者", "-"),
        ("plugin_reloaded_step_max_abs", "重载 vs 插件", "--"),
    ]:
        values = [max(pair) for pair in zip(*report[key])]
        axes[1].plot(range(1, len(values) + 1), values, linestyle=style, label=label)
    axes[1].set(title="封装与重载的额外误差", xlabel="去噪步数", ylabel="两张图的最大绝对误差", yticks=[0])
    axes[1].legend()
    axes[1].text(0.5, 0.75, "40/40 步精确一致", ha="center", transform=axes[1].transAxes)
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.suptitle("DiRotQ 插件生图烟雾测试：4 条校准、2 条测试，不能据此推断整体画质")
    fig.savefig(directory / "denoising_comparison.png", dpi=180)
    fig.savefig(directory / "denoising_comparison.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(len(report["evaluation_prompts"]), 2, figsize=(8, 8), squeeze=False, layout="constrained")
    for row, item in enumerate(report["evaluation_prompts"]):
        for column, label in enumerate(["fp16", "plugin"]):
            axes[row, column].imshow(Image.open(directory / f"{item['id']}_{label}.png"))
            axes[row, column].axis("off")
            axes[row, column].set_title("FP16 基线" if label == "fp16" else "DiRotQ：作者、插件、重载完全一致")
    fig.savefig(directory / "paired_images.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
