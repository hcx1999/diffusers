"""Score a fully saved A/B paired run without rerunning performance profiling."""

import argparse
import csv
import json
import math
import shutil
import traceback
from pathlib import Path

import lpips
import torch
from backend import environment, gpu_process_ids
from evaluate import stats
from PIL import Image, ImageDraw
from protocol import digest, require_single_gpu_process, write_json
from quality_metrics import CLIP_ID, CLIP_REVISION, read_quality_pairs, score_pair
from transformers import CLIPModel, CLIPProcessor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--report", type=Path, default=Path("QUALITY_RESULTS.md"))
    args = parser.parse_args()
    meta, pairs = read_quality_pairs(args.paired_run)
    if not meta.get("source_sha256"):
        raise ValueError("Generation source snapshots are missing")
    for name, sha in meta["source_sha256"].items():
        if digest(args.paired_run / "source" / name) != sha:
            raise ValueError("Generation source snapshot hash mismatch")
    if meta["actual_compiler"]["A"] != meta["actual_compiler"]["B"]:
        raise ValueError("Generation A/B compiler configurations differ")
    if meta["actual_compiler_after"] != meta["actual_compiler"]:
        raise ValueError("Generation compiler configuration changed")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "comparisons").mkdir()
    (args.output / "source").mkdir()
    sources = (
        "evaluate_quality.py",
        "quality_metrics.py",
        "evaluate.py",
        "protocol.py",
        "backend.py",
        "env.sh",
        "environment.lock.txt",
    )
    for name in sources:
        shutil.copy2(name, args.output / "source" / name)
    evaluation = {
        "status": "started",
        "paired_run": str(args.paired_run),
        "generation_metadata_sha256": digest(args.paired_run / "metadata.json"),
        "generation_records_sha256": digest(args.paired_run / "records.jsonl"),
        "source_sha256": {name: digest(name) for name in sources},
        "device": args.device,
        "clip_model": CLIP_ID,
        "clip_revision": CLIP_REVISION,
        "lpips": "alex v0.1; RGB[-1,1], original resolution",
    }
    write_json(args.output / "metadata.json", evaluation)
    try:
        if args.device == "cuda":
            torch.empty(1, device="cuda")  # Establish this process's CUDA context before checking process count.
            evaluation["environment"] = environment()
            if evaluation["environment"]["gpu_uuid"] != meta["environment"]["gpu_uuid"]:
                raise ValueError("Use the same selected GPU as the generation run")
            require_single_gpu_process(gpu_process_ids())
        clip = CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REVISION, local_files_only=True).eval().to(args.device)
        processor = CLIPProcessor.from_pretrained(CLIP_ID, revision=CLIP_REVISION, local_files_only=True)
        perceptual = lpips.LPIPS(net="alex", version="0.1").eval().to(args.device)
        lpips_weights = Path(lpips.__file__).parent / "weights" / "v0.1" / "alex.pth"
        evaluation["lpips_weights_sha256"] = digest(lpips_weights)
        checkpoints = Path(torch.hub.get_dir()) / "checkpoints"
        evaluation["alexnet_checkpoint_sha256"] = {p.name: digest(p) for p in checkpoints.glob("alexnet*.pth")}
        evaluation["metric_precision"] = {
            "clip_parameters": str(next(clip.parameters()).dtype),
            "lpips_parameters": str(next(perceptual.parameters()).dtype),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        }
        scores = []
        with (args.output / "quality.csv").open("w", newline="") as f:
            writer = None
            for index, (ra, rb) in enumerate(pairs):
                if args.device == "cuda":
                    require_single_gpu_process(gpu_process_ids())
                with Image.open(args.paired_run / ra["image"]) as a, Image.open(args.paired_run / rb["image"]) as b:
                    ia, ib = a.convert("RGB"), b.convert("RGB")
                metrics = score_pair(clip, processor, perceptual, ia, ib, ra["prompt"], args.device)
                if not all(
                    math.isfinite(metrics[k]) for k in ("clipscore_fp16", "clipscore_fp8", "lpips_fp8_vs_fp16")
                ):
                    raise ValueError("Non-finite metric value")
                if args.device == "cuda":
                    require_single_gpu_process(gpu_process_ids())
                row = {
                    "id": ra["id"],
                    "seed": ra["seed"],
                    "prompt": ra["prompt"],
                    **metrics,
                    "clipscore_delta_fp8_minus_fp16": metrics["clipscore_fp8"] - metrics["clipscore_fp16"],
                    "image_fp16": ra["image"],
                    "image_fp8": rb["image"],
                    "pixel_sha256_fp16": ra["pixel_sha256"],
                    "pixel_sha256_fp8": rb["pixel_sha256"],
                }
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                scores.append(row)
                ta, tb = ia.copy(), ib.copy()
                ta.thumbnail((512, 512))
                tb.thumbnail((512, 512))
                panel = Image.new("RGB", (1024, 552), "white")
                panel.paste(ta, (0, 40))
                panel.paste(tb, (512, 40))
                draw = ImageDraw.Draw(panel)
                draw.text(
                    (8, 8), f"A FP16 | {ra['id']} seed={ra['seed']} CLIP={metrics['clipscore_fp16']:.3f}", fill="black"
                )
                draw.text(
                    (520, 8),
                    f"B FP8 | CLIP={metrics['clipscore_fp8']:.3f} LPIPS={metrics['lpips_fp8_vs_fp16']:.4f}",
                    fill="black",
                )
                panel.save(args.output / "comparisons" / f"{ra['id']}_seed{ra['seed']}.png")
                print(f"quality {index + 1}/{len(pairs)} {ra['id']} " + json.dumps(metrics), flush=True)
        matches = {}
        for i in (1, 2, 3):
            old = Path(f"outputs/stability_gpu6_20261118/round{i}_attempt1/records.jsonl")
            if old.exists():
                old_rows = {
                    (r["id"], r["seed"], r["group"]): r["pixel_sha256"]
                    for r in [json.loads(x) for x in old.read_text().splitlines()]
                }
                matches[str(i)] = {
                    g: sum(
                        old_rows.get((ra["id"], ra["seed"], g)) == r["pixel_sha256"]
                        for ra, rb in pairs
                        for r in (ra, rb)
                        if r["group"] == g
                    )
                    for g in ("A", "B")
                }
        summary = {
            "cases": len(scores),
            "model_id": meta["config"]["model_id"],
            "model_revision": meta["config"]["model_revision"],
            "config": meta["config"],
            "gpu_uuid": meta["environment"]["gpu_uuid"],
            "clipscore_fp16": stats([r["clipscore_fp16"] for r in scores]),
            "clipscore_fp8": stats([r["clipscore_fp8"] for r in scores]),
            "clipscore_delta_fp8_minus_fp16": stats([r["clipscore_delta_fp8_minus_fp16"] for r in scores]),
            "lpips_fp8_vs_fp16": stats([r["lpips_fp8_vs_fp16"] for r in scores]),
            "truncated_prompts": sum(r["clip_text_truncated"] for r in scores),
            "pixel_identical_to_stability_rounds": matches,
            "metric_definition": {
                "clip": "max(100*cos(CLIP image,text),0)",
                "clip_model": CLIP_ID,
                "clip_revision": CLIP_REVISION,
                "clip_preprocessing": "CLIPProcessor native resize/crop; text limit77",
                "lpips": "AlexNet v0.1; original-resolution RGB mapped to [-1,1]",
            },
            "timing_scope": "Quality collection and evaluation are separate from the completed three-process speed experiment",
        }
        write_json(args.output / "summary.json", summary)
        with (args.output / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "group",
                    "cases",
                    "clipscore_mean",
                    "clipscore_std",
                    "lpips_vs_fp16_mean",
                    "lpips_vs_fp16_std",
                ],
            )
            writer.writeheader()
            for g, key in (("A", "clipscore_fp16"), ("B", "clipscore_fp8")):
                writer.writerow(
                    {
                        "group": g,
                        "cases": len(scores),
                        "clipscore_mean": summary[key]["mean"],
                        "clipscore_std": summary[key]["std"],
                        "lpips_vs_fp16_mean": 0.0 if g == "A" else summary["lpips_fp8_vs_fp16"]["mean"],
                        "lpips_vs_fp16_std": 0.0 if g == "A" else summary["lpips_fp8_vs_fp16"]["std"],
                    }
                )
        c = summary["clipscore_fp16"]
        q = summary["clipscore_fp8"]
        p = summary["lpips_fp8_vs_fp16"]
        report = [
            "# GPU6 SD3 FP16/FP8质量评估",
            "",
            f"已实际评估{len(scores)}组Prompt/seed配对。使用与稳定性实验相同的100条formal Prompt和seed42，1024×1024、28步、guidance7、compile default/fullgraph=False。所有图片在GPU6上一次配对生成并完整保存，未运行profiler。",
            "",
            "| 指标 | A FP16 | B FP8 |",
            "|---|---:|---:|",
            f"| CLIPScore mean ± std | {c['mean']:.6f} ± {c['std']:.6f} | {q['mean']:.6f} ± {q['std']:.6f} |",
            f"| LPIPS 对同Prompt/seed FP16 | 0（自比较定义） | {p['mean']:.6f} ± {p['std']:.6f} |",
            "",
            f"配对CLIPScore差值（FP8−FP16）：{summary['clipscore_delta_fp8_minus_fp16']['mean']:+.6f}。CLIPScore越高表示图文一致性越强；LPIPS越小表示越接近FP16参考，不能单独衡量绝对美观。",
            "",
            f"CLIP使用固定ViT-L/14 revision {CLIP_REVISION}和原生图像预处理；文本最多77 tokens，{summary['truncated_prompts']}条被截断。LPIPS使用AlexNet v0.1、原始1024分辨率RGB[-1,1]。模型和checkpoint哈希、指标精度标志保存在evaluation/metadata.json。",
            "",
            f"新图片与三个既有稳定性轮次逐像素相同的数量（每组满分100）：{matches}。本次指标只对应本次保存的完整图片集；此前600次速度计时和正式400样本结果均未改写。",
            "",
            f"产物：{args.output}/quality.csv、summary.json、summary.csv和100张带分数的并排图；完整200张原图在{args.paired_run}/images。",
            "",
            "本轮修改：stability.py增加可选--save-all-images；quality_metrics.py复用原evaluate.py的指标计算并校验图片配对；evaluate_quality.py生成质量结果；新增tests/test_quality.py及QUALITY_PLAN.md。核心Pipeline/Scheduler未修改。",
            "",
            "```bash",
            "export QEC_GPU_UUID=GPU-a99f36c4-757c-90fc-2964-72493f2e0e42",
            "source env.sh",
            "python stability.py --round 3 --save-all-images --output outputs/my_quality_generation",
            "python evaluate_quality.py --paired-run outputs/my_quality_generation --output outputs/my_quality_evaluation --device cuda",
            "```",
            "",
        ]
        args.report.write_text("\n".join(report))
        evaluation["status"] = "complete"
        evaluation["cases"] = len(scores)
        print(json.dumps(summary, indent=2), flush=True)
    except Exception:
        evaluation["status"] = "failed"
        evaluation["error"] = traceback.format_exc()
        raise
    finally:
        write_json(args.output / "metadata.json", evaluation)


if __name__ == "__main__":
    main()
