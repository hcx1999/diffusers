"""Compare identical PixArt execution optimizations with and without INT4."""

import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from dirotq_plugin import PreparedPlugin, cached_text, quantized
from dirotq_plugin._modulation import fused_modulation
from run_screening import generate, load_pipeline


@torch.no_grad()
def main(cache, output):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = json.loads(Path("auto_eval_1.json").read_text())
    pipe = load_pipeline(cache / "pixart_sigma")
    pipe.transformer.fuse_qkv_projections()
    pipe.transformer.eval()
    adapter = PreparedPlugin(pipe, cache / "auto20.safetensors")
    modes = ["fp16", "auto", "fp16_fast", "auto_fast"]
    rows = []
    for idx in range(-1, 8):
        prompt = source["records"][idx]
        j = idx % 4
        refs = {}
        for mode in modes[j:] + modes[:j]:
            base = mode.split("_")[0]
            with ExitStack() as stack:
                if base == "auto":
                    stack.enter_context(quantized(pipe, adapter))
                torch.cuda.synchronize()
                start = time.perf_counter()
                if mode.endswith("_fast"):
                    stack.enter_context(cached_text(pipe))
                    stack.enter_context(fused_modulation(pipe))
                image = generate(pipe, prompt, source["settings"])
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            assert torch.isfinite(image).all()
            exact = base not in refs or torch.equal(refs[base], image)
            refs[base] = image
            rows.append({"mode": mode, "index": idx, "seconds": seconds, "exact": exact, "id": prompt["id"]})
            print("Mode", idx, mode, round(seconds, 4), exact, flush=True)
        (output / "ablation.json").write_text(json.dumps(rows, indent=2))
    print("Done", flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
