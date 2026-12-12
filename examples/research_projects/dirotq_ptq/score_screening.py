import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from screening_plan import fingerprint
from smoke import write_json


def bootstrap(values, categories, *, repeats=10000, seed=20261212):
    values = np.asarray(values, dtype=np.float64)
    categories = np.asarray(categories)
    rng = np.random.default_rng(seed)
    totals = np.zeros(repeats)
    for category in sorted(set(categories)):
        group = values[categories == category]
        totals += group[rng.integers(len(group), size=(repeats, len(group)))].sum(axis=1)
    distribution = totals / len(values)
    return {"mean": float(values.mean()), "ci95": np.quantile(distribution, [0.025, 0.975]).tolist()}


def summarize(records):
    summary = {}
    for label, subset in [("all", records)] + [
        (category, [r for r in records if r["category"] == category])
        for category in sorted({r["category"] for r in records})
    ]:
        summary[label] = {"count": len(subset)}
        for metric in ["clip_fp16", "clip_dirotq", "clip_delta", "lpips", "psnr_db"]:
            summary[label][metric] = bootstrap([r[metric] for r in subset], [r["category"] for r in subset])
    return summary


def read_run(directory, plan, mode):
    run = json.loads((directory / "run.json").read_text())
    if run["status"] != "complete" or run["mode"] != mode or run["plan_sha256"] != fingerprint(plan):
        raise ValueError(f"Incomplete or mismatched generation: {directory}")
    if run["progress"] != len(plan["evaluation"]):
        raise ValueError(f"Missing generated samples: {directory}")
    return run


@torch.no_grad()
def main(args):
    import lpips
    from transformers import CLIPModel, CLIPProcessor

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    plan = json.loads(args.plan.read_text())
    runs = {
        mode: read_run(directory, plan, mode) for mode, directory in [("fp16", args.fp16), ("dirotq", args.dirotq)]
    }
    provenance = json.loads((args.metric_models / "provenance.json").read_text())
    torch.hub.set_dir(str(args.metric_models / "torch"))
    perceptual = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().to("cuda")
    clip = CLIPModel.from_pretrained(args.metric_models / "clip", local_files_only=True).eval().to("cuda")
    processor = CLIPProcessor.from_pretrained(args.metric_models / "clip", local_files_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "scoring",
        "plan_sha256": fingerprint(plan),
        "metric_models": provenance,
        "definitions": {
            "clip": "100 * max(cosine(image_embedding, text_embedding), 0); higher means text alignment",
            "lpips": "LPIPS alex v0.1 on RGB 1024x1024 PNGs in [-1,1]; difference from FP16, not an absolute quality score",
            "psnr_db": "10 log10(1/MSE) on RGB PNG pixels divided by 255; similarity, not absolute quality",
            "statistics": "paired category-stratified bootstrap, 10000 resamples, seed 20261212, 95% percentile intervals",
            "clip_delta": "DiRotQ minus FP16 for each paired prompt and seed",
        },
        "precision": "float32, TF32 disabled",
        "runs": runs,
        "records": [],
        "formal_noninferiority_test": False,
        "native_low_bit_execution": False,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    for index, item in enumerate(plan["evaluation"], start=1):
        paths = [directory / "images" / (item["id"] + ".png") for directory in [args.fp16, args.dirotq]]
        images = [Image.open(path).convert("RGB") for path in paths]
        if any(image.size != (plan["settings"]["width"], plan["settings"]["height"]) for image in images):
            raise ValueError(f"Unexpected image size for {item['id']}")
        batch = processor(text=[item["prompt"]] * 2, images=images, return_tensors="pt", padding=True, truncation=True)
        outputs = clip(**batch.to("cuda"))
        scores = (100 * (outputs.image_embeds * outputs.text_embeds).sum(-1).clamp(min=0)).cpu().tolist()
        pixels = [np.asarray(image, dtype=np.float32) / 255 for image in images]
        tensors = [torch.from_numpy(pixel).permute(2, 0, 1).unsqueeze(0).to("cuda") for pixel in pixels]
        perceptual_distance = perceptual(tensors[0] * 2 - 1, tensors[1] * 2 - 1).item()
        mse = float(np.mean((pixels[0].astype(np.float64) - pixels[1]) ** 2))
        if mse == 0:
            raise ValueError("Unexpected identical images; inspect pairing before scoring")
        report["records"].append(
            {
                "id": item["id"],
                "category": item["category"],
                "seed": item["seed"],
                "prompt": item["prompt"],
                "clip_fp16": scores[0],
                "clip_dirotq": scores[1],
                "clip_delta": scores[1] - scores[0],
                "lpips": perceptual_distance,
                "psnr_db": float(10 * np.log10(1 / mse)),
                "mse": mse,
                "image_sha256": {
                    mode: hashlib.sha256(path.read_bytes()).hexdigest()
                    for mode, path in zip(["fp16", "dirotq"], paths)
                },
            }
        )
        if index % 10 == 0:
            write_json(args.output / "metrics.json", report)
            print(f"Scored {index}/{len(plan['evaluation'])}", flush=True)
    report["summary"] = summarize(report["records"])
    report["status"] = "complete"
    write_json(args.output / "metrics.json", report)
    print(json.dumps(report["summary"]["all"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["plan", "fp16", "dirotq", "metric-models", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
