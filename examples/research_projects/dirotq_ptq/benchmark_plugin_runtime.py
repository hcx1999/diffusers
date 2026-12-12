"""Measure deployment, adapter reuse and fused PixArt operations on the same inputs."""

import gc
import hashlib
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from dirotq_plugin import PreparedPlugin, cached_text, deploy, quantize, restore
from dirotq_plugin._modulation import affine, fused_modulation
from run_screening import generate, load_pipeline


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def measure(fn):
    start = clock()
    value = fn()
    return value, clock() - start


@torch.no_grad()
def main(cache, output):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ref = json.loads(Path("auto_eval_0.json").read_text())
    pipe = load_pipeline(cache / "pixart_sigma")
    pipe.transformer.fuse_qkv_projections()
    pipe.transformer.eval()
    ckpt = cache / "auto20.safetensors"
    result = {"gpu": torch.cuda.get_device_name(), "settings": ref["settings"], "records": []}
    path = output / "runtime.json"

    def write():
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    def render(mode, index):
        item = ref["records"][index]
        torch.cuda.reset_peak_memory_stats()
        idle = torch.cuda.memory_allocated()
        with ExitStack() as stack:
            wrappers = stack.enter_context(cached_text(pipe)) if "kv" in mode else []
            if "fused" in mode:
                stack.enter_context(fused_modulation(pipe))
            img, secs = measure(lambda: generate(pipe, item, ref["settings"]))
            peak = torch.cuda.max_memory_allocated()
        assert torch.isfinite(img).all()
        rgb = (img[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().clip(0, 255).astype("uint8")
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
        exact = digest == item["fp16" if "fp16" in mode else "auto"]["rgb_sha256"]
        hits = sum(w.hits for w in wrappers)
        print("Mode", index, mode, round(secs, 5), exact, hits, flush=True)
        result["records"].append(
            {
                "mode": mode,
                "index": index,
                "seconds": secs,
                "idle": idle,
                "peak": peak,
                "rgb_exact": exact,
                "cache_hits": hits,
            }
        )
        write()

    for i in range(2):
        render("fp16", i)
    result["fresh_s"] = []
    for _ in range(3):
        _, secs = measure(lambda: quantize(pipe, ckpt))
        result["fresh_s"].append(secs)
        restore(pipe)
    ready, result["prepare_s"] = measure(lambda: PreparedPlugin(pipe, ckpt))
    result["reuse_s"] = []
    for _ in range(10):
        _, secs = measure(lambda: quantize(pipe, ready))
        result["reuse_s"].append(secs)
        restore(pipe)
    quantize(pipe, ready)
    render("reversible", 0)
    render("reversible", 1)
    restore(pipe)
    gc.collect()
    deploy(pipe, ready)
    ready = None
    gc.collect()
    render("deploy", 0)
    render("deploy", 1)
    render("deploy_kv", 1)
    for n in (1024, 2304, 4096):
        x = torch.randn((2, n, 1152), device="cuda", dtype=torch.float16)
        g = torch.randn((2, 6, 1152), device="cuda", dtype=torch.float16)[:, 2:3]
        for y in (torch.randn_like(x), torch.randn_like(g)):
            torch.testing.assert_close(affine(x, g, y), x * g + y, rtol=0, atol=0)
    del x, y, g
    modes = ["deploy", "deploy_kv", "deploy_fused", "deploy_kv_fused"]
    render("deploy_fused", 1)
    render("deploy_kv_fused", 1)
    for i in range(8):
        j = i % len(modes)
        for mode in modes[j:] + modes[:j]:
            render(mode, i + 2)
    result["complete"] = True
    write()
    print("Done", flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
