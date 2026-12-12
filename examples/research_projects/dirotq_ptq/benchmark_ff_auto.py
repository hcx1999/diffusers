"""Test frozen layer assignments on fresh MJHQ prompts with paired FP16 runs."""

import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import lpips
import numpy as np
import torch
from benchmark_rotation import arguments
from benchmark_rotation_pipeline import evaluate_clip
from PIL import Image
from run_screening import generate, load_pipeline
from screening_plan import fingerprint, normalized
from select_ff_layers import prepare, switch


def held_out(plan, reference, shard):
    path = reference / "datasets/mjhq_5000_samples.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != plan["source_sha256"][path.name]:
        raise ValueError("MJHQ source changed")
    seen = {normalized(row["prompt"]) for row in plan["calibration"] + plan["evaluation"]}
    groups = defaultdict(list)
    for key, item in sorted(json.loads(path.read_text()).items()):
        text = normalized(item["prompt"])
        if not text or text in seen:
            continue
        seen.add(text)
        groups[item["category"]].append(
            {
                "id": key,
                "category": item["category"],
                "prompt": item["prompt"],
                "seed": int(fingerprint({"ff_auto": key})[:8], 16) % 2**31,
            }
        )
    if len(groups) != 10 or min(map(len, groups.values())) < 4:
        raise ValueError("Insufficient independent prompts")
    items = []
    for _, group in sorted(groups.items()):
        ordered = sorted(group, key=lambda item: fingerprint({"heldout": item["id"]}))
        items.extend(ordered[shard:4:2])
    return items


def assignments(selection):
    choices = {
        "fp16": None,
        "fixed": selection["fixed"],
        "auto": selection["selected"]["layers"],
        "local": selection["matched_local"],
        "error_only": selection["matched_error_only"],
    }
    unique = {}
    aliases = {}
    for name, layers in choices.items():
        match = next((k for k, v in unique.items() if v == layers), None)
        if match is None:
            unique[name] = layers
        else:
            aliases[name] = match
    return unique, aliases


def image_distances(records, images, modes, models):
    torch.hub.set_dir(str(models / "torch"))
    net = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().to("cuda")
    for record, group in zip(records, images, strict=True):
        tensors = {m: torch.from_numpy(p).permute(2, 0, 1)[None].cuda().float() / 127.5 - 1 for m, p in group.items()}
        for m in modes:
            record[m]["lpips"] = 0.0 if m == "fp16" else net(tensors["fp16"], tensors[m]).item()


@torch.no_grad()
def main(args):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    shard = int(os.environ["FF_SHARD"])
    if shard not in (0, 1):
        raise ValueError("Expected one of two balanced shards")
    plan = json.loads((args.calibration.parent / "plan.json").read_text())
    selection = json.loads(args.output.with_name("auto_refine.json").read_text())
    if selection["status"] != "complete" or selection["plan_sha256"] != fingerprint(plan):
        raise ValueError("Selection and plan mismatch")
    for name, digest in selection["source_sha256"].items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed experiment source: {name}")
    choices, aliases = assignments(selection)
    modes = list(choices)
    items = held_out(plan, args.reference, shard)
    rng = np.random.default_rng(20261212 + shard)
    rng.shuffle(items)
    orders = []
    while len(orders) < len(items):
        base = modes.copy()
        rng.shuffle(base)
        orders.extend([base[i:] + base[:i] for i in range(len(modes))])
    orders = orders[: len(items)]
    rng.shuffle(orders)
    report = {
        "status": "running",
        "shard": shard,
        "settings": plan["settings"],
        "plan_sha256": fingerprint(plan),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "selection_sha256": fingerprint(selection),
        "gpu": torch.cuda.get_device_name(),
        "device": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__,
        "choices": choices,
        "aliases": aliases,
        "records": [],
    }
    pipe = load_pipeline(args.model)
    pipe.transformer.fuse_qkv_projections()
    slots, samples, teacher = prepare(args, pipe.transformer, plan)
    del samples, teacher
    for mode in modes:
        switch(pipe.transformer, slots, choices[mode])
        generate(pipe, plan["calibration"][0], plan["settings"])
    print("Ready", shard, modes, flush=True)
    images = []
    for item, order in zip(items, orders, strict=True):
        record = {**item, "order": order}
        group = {}
        for mode in order:
            switch(pipe.transformer, slots, choices[mode])
            torch.cuda.synchronize()
            start = time.perf_counter()
            output = generate(pipe, item, plan["settings"])
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            if not torch.isfinite(output).all():
                raise RuntimeError("Nonfinite image")
            pixels = (output[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
            group[mode] = pixels
            record[mode] = {"seconds": seconds, "rgb_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}
        images.append(group)
        report["records"].append(record)
        if len(images) % 5 == 0:
            print("Completed", shard, len(images), flush=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    models = args.model.parent / "metric_models"
    evaluate_clip(report["records"], images, modes, models / "clip")
    image_distances(report["records"], images, modes, models)
    directory = args.calibration.parent / "ff_auto_images" / args.output.stem
    directory.mkdir(parents=True, exist_ok=True)
    for record, group in zip(report["records"], images, strict=True):
        for mode, pixels in group.items():
            Image.fromarray(pixels).save(directory / (record["id"] + "_" + mode + ".png"), compress_level=1)
    report["status"] = "complete"
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(arguments())
