"""Evaluate the exported plugin against paired FP16 images on unseen MJHQ prompts."""

import argparse
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import lpips
import torch
from benchmark_rotation_pipeline import evaluate_clip
from dirotq_plugin import quantize
from PIL import Image
from run_screening import generate, load_pipeline
from screening_plan import fingerprint, normalized


def samples(plan, prior, reference):
    seen = {normalized(r["prompt"]) for r in plan["calibration"] + plan["evaluation"] + prior}
    path = reference / "datasets/mjhq_5000_samples.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != plan["source_sha256"][path.name]:
        raise ValueError("Unexpected MJHQ source")
    groups = defaultdict(list)
    for key, item in sorted(json.loads(path.read_text()).items()):
        text = normalized(item["prompt"])
        if not text or text in seen:
            continue
        seen.add(text)
        groups[item["category"]].append(
            {
                "id": key,
                "prompt": item["prompt"],
                "category": item["category"],
                "seed": int(fingerprint({"plugin_seed": key})[:8], 16) % 2**31,
            }
        )
    if len(groups) != 10 or min(map(len, groups.values())) < 50:
        raise ValueError("Insufficient disjoint MJHQ prompts")
    rng = random.Random(20261213)
    result = []
    for category in sorted(groups):
        result.extend(rng.sample(groups[category], 50))
    rng.shuffle(result)
    return result


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@torch.no_grad()
def main(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    plan = json.loads((args.run / "plan.json").read_text())
    prior = []
    for i in range(2):
        old = json.loads((args.prior / f"auto_eval_{i}.json").read_text())
        if old["status"] != "complete" or old["plan_sha256"] != fingerprint(plan):
            raise ValueError("Unexpected prior run")
        prior.extend(old["records"])
    items = samples(plan, prior, args.reference)
    selected = items[args.shard :: args.shards]
    folder = args.output / f"shard_{args.shard}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "result.json"
    meta = {
        "gpu": torch.cuda.get_device_name(),
        "uuid": os.getenv("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__,
        "plan": fingerprint(plan),
        "samples": fingerprint(items),
        "settings": plan["settings"],
        "checkpoint": hashlib.sha256((args.cache / "auto20.safetensors").read_bytes()).hexdigest(),
        "shard": args.shard,
        "shards": args.shards,
        "count": len(selected),
        "status": "running",
        "records": [],
    }
    if path.exists():
        saved = json.loads(path.read_text())
        for key in ("plan", "samples", "checkpoint", "shard", "shards"):
            if meta[key] != saved[key]:
                raise ValueError(f"Mismatch in resumed {key}")
        meta["records"] = saved["records"]
    save(path, meta)
    pipe = load_pipeline(args.cache / "pixart_sigma")
    model = pipe.transformer
    model.fuse_qkv_projections()
    blocks = model.transformer_blocks
    variants = {"fp16": [b.ff for b in blocks]}
    layers = quantize(pipe, args.cache / "auto20.safetensors")
    assert list(layers) == old["choices"]["auto"]
    variants["auto"] = [b.ff for b in blocks]

    def render(mode, item):
        for block, ff in zip(blocks, variants[mode], strict=True):
            block.ff = ff
        torch.cuda.synchronize()
        start = time.perf_counter()
        image = generate(pipe, item, plan["settings"])[0]
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if not torch.isfinite(image).all():
            raise ValueError("Nonfinite image")
        pixels = (image.permute(1, 2, 0).float().cpu().numpy() * 255).round().clip(0, 255).astype("uint8")
        return elapsed, pixels

    for mode in variants:
        render(mode, plan["calibration"][0])
    models = args.run.parents[1] / "metric_models"
    torch.hub.set_dir(str(models / "torch"))
    net = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().cuda()
    import numpy as np

    print("Ready", args.shard, len(selected), flush=True)
    for i, item in enumerate(selected):
        if i < len(meta["records"]):
            assert item["id"] == meta["records"][i]["id"]
            continue
        order = list(variants)[:: (-1 if (i + args.shard) % 2 else 1)]
        row = {**item, "order": order, "uuid": meta["uuid"]}
        images = {}
        for mode in order:
            seconds, pixels = render(mode, item)
            images[mode] = pixels
            row[mode] = {"seconds": seconds, "sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}
        a, b = [torch.from_numpy(images[m]).permute(2, 0, 1)[None].cuda().float() / 127.5 - 1 for m in variants]
        row["lpips"] = net(a, b).item()
        for mode in variants:
            Image.fromarray(images[mode]).save(folder / f"{item['id']}_{mode}.png", compress_level=1)
        meta["records"].append(row)
        if (i + 1) % 5 == 0 or i + 1 == len(selected):
            save(path, meta)
            print("Generated", i + 1, time.time(), flush=True)
    images = []
    for row in meta["records"]:
        group = {}
        for mode in variants:
            with Image.open(folder / f"{row['id']}_{mode}.png") as im:
                group[mode] = np.array(im)
            assert hashlib.sha256(group[mode].tobytes()).hexdigest() == row[mode]["sha256"]
        images.append(group)
    evaluate_clip(meta["records"], images, list(variants), models / "clip")
    meta["status"] = "complete"
    save(path, meta)
    print("Complete", args.shard, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("cache", "run", "prior", "output", "reference"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    main(parser.parse_args())
