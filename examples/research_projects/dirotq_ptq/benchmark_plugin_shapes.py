"""Paired timings on PixArt-Sigma with fixed spatial sizes and distinct prompts in a batch."""

import json
import sys
import time
from pathlib import Path

import torch
from dirotq_plugin import quantize
from run_screening import load_pipeline


@torch.no_grad()
def main(cache, output):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ref = json.loads(Path("auto_eval_0.json").read_text())
    pipe = load_pipeline(cache / "pixart_sigma")
    pipe.transformer.fuse_qkv_projections()
    blocks = pipe.transformer.transformer_blocks
    variants = {"fp16": [b.ff for b in blocks]}
    quantize(pipe, cache / "auto20.safetensors")
    variants["auto"] = [b.ff for b in blocks]
    rows = []
    settings = {**ref["settings"], "use_resolution_binning": False}
    for size, batch in [(512, 1), (768, 1), (1024, 1), (1024, 2), (1024, 4), (1024, 8)]:
        settings.update(height=size, width=size)
        for i in range(3):
            prompts = [r["prompt"] for r in ref["records"][i : i + batch]]
            order = ["fp16", "auto"] if i < 2 else ["auto", "fp16"]
            for mode in order:
                for block, ff in zip(blocks, variants[mode], strict=True):
                    block.ff = ff
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.perf_counter()
                image = pipe(
                    prompts, generator=torch.Generator("cpu").manual_seed(i + 80), output_type="pt", **settings
                ).images
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                assert image.shape == (batch, 3, size, size) and torch.isfinite(image).all()
                del image
                rows.append(
                    {"mode": mode, "size": size, "batch": batch, "repeat": i, "warmup": i == 0, "seconds": elapsed}
                )
                print(size, batch, i, mode, round(elapsed, 4), flush=True)
                (output / "shapes.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
