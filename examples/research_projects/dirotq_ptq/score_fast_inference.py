"""Compare RGB outputs to the paired frozen INT4 and FP16 references."""

import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

import lpips
import numpy as np
import torch
from benchmark_rotation_pipeline import evaluate_clip
from PIL import Image


def read(path, digest):
    with Image.open(path) as im:
        pixels = np.array(im)
    if hashlib.sha256(pixels.tobytes()).hexdigest() != digest:
        raise ValueError(f"Image mismatch: {path}")
    return pixels


@torch.no_grad()
def main(root, groups):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    samples = json.loads((root / "samples.json").read_text())
    models = root.parent / "metric_models"
    torch.hub.set_dir(str(models / "torch"))
    metric = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().cuda()
    rows = []
    pictures = []
    for item in samples:
        folder = root.parent / "parallel_500_v1" / item["shard"]
        group = {m: read(folder / f"{item['id']}_{m}.png", item[m]["sha256"]) for m in ("fp16", "auto")}
        pictures.append(group)
        rows.append({"id": item["id"], "prompt": item["prompt"], "fp16": {}, "auto": {}})
    summaries = {}
    for name in groups:
        data = json.loads((root / name / "summary.json").read_text())
        assert data["status"] == "complete"
        for r in data["records"]:
            i = r["index"]
            if i < 0:
                continue
            assert rows[i]["id"] == r["id"]
            mode = r["mode"]
            key = name + "_" + mode
            pixels = read(root / name / f"{i}_{mode}.png", r["sha256"])
            if mode == "base" and not np.array_equal(pixels, pictures[i][data.get("precision", "auto")]):
                raise ValueError("Plugin baseline drift")
            pictures[i][key] = pixels
            rows[i][key] = {"seconds": r["seconds"], "exact": r["exact"]}
    modes = list(pictures[0])
    for row, group in zip(rows, pictures, strict=True):
        assert set(group) == set(modes)
        tensors = {m: torch.from_numpy(v).permute(2, 0, 1)[None].cuda().float() / 127.5 - 1 for m, v in group.items()}
        for mode in modes:
            for base in ("fp16", "auto"):
                row[mode]["lpips_" + base] = metric(tensors[base], tensors[mode]).item()
    evaluate_clip(rows, pictures, modes, models / "clip")
    for mode in modes:
        keys = ["clip", "lpips_auto", "lpips_fp16"]
        if mode not in ("auto", "fp16"):
            keys.append("seconds")
        summaries[mode] = {k: mean(r[mode][k] for r in rows) for k in keys}
        summaries[mode]["matches"] = sum(r[mode].get("exact", False) for r in rows)
        print(mode, summaries[mode], flush=True)
    (root / ("quality_" + "_".join(groups) + ".json")).write_text(
        json.dumps({"summary": summaries, "records": rows}, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
