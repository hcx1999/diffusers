"""Use first-step FFN reconstruction errors on a separate warmup prompt to select 14 down projections."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from benchmark_ff_down import UpOnly, make_ffn
from benchmark_rotation import arguments, structured
from benchmark_rotation_pipeline import DirectUp, evaluate_clip
from native_int4 import load_packer
from reference import load_reference
from run_screening import generate, load_pipeline
from safetensors import safe_open
from score_screening import bootstrap
from screening_plan import fingerprint


@torch.no_grad()
def main(args):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    plan = json.loads((args.calibration.parent / "plan.json").read_text())
    cache = torch.load(
        args.teacher_cache.parent / "rotation_hessians_128_v1.pt", map_location="cpu", weights_only=True
    )
    prior = json.loads(args.output.with_name("ff_down.json").read_text())
    if (
        prior["status"] != "complete"
        or prior["plan_sha256"] != fingerprint(plan)
        or cache["plan"] != fingerprint(plan)
    ):
        raise ValueError("Expected a matching FFN screen")
    for name, digest in prior["source_sha256"].items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed since screening: {name}")
    errors = [row["vs_fp16_down"]["relative_rmse"] for row in prior["checks"]]
    selected = sorted(np.argsort(errors)[:14].tolist())
    print("Selected down projections", selected, flush=True)
    reference = load_reference(args.reference)
    packer = load_packer(args.reference)
    pipe = load_pipeline(args.model)
    pipe.transformer.fuse_qkv_projections()
    blocks = pipe.transformer.transformer_blocks
    warmup = plan["evaluation"][3]
    items = [{k: r[k] for k in ("id", "category", "prompt", "seed")} for r in prior["records"]]
    if any(i["prompt"] == warmup["prompt"] for i in items):
        raise ValueError("Overlapping warmup prompt")
    inputs = {}

    def capture(i, x):
        if i not in inputs:
            inputs[i] = x.detach().contiguous().clone()

    hooks = [blocks[i].ff.register_forward_pre_hook(lambda m, values, i=i: capture(i, values[0])) for i in selected]
    generate(pipe, warmup, plan["settings"])
    for hook in hooks:
        hook.remove()
    slots = []
    with safe_open(str(args.calibration / "integer_codes/codes.safetensors"), framework="pt", device="cuda") as source:
        for i, b in enumerate(blocks):
            if i in selected:
                versions, check = make_ffn(i, b.ff, cache, source, reference, packer, inputs[i])
                candidate = versions["both"]
                if abs(check["vs_fp16_down"]["relative_rmse"] - errors[i]) > 0.001:
                    raise ValueError("Layer selection probe did not reproduce")
            else:
                h = cache["hessians"][f"transformer_blocks.{i}.ff.net.0.proj"].cuda()
                probe = structured([b.ff.net[0].proj], h, reference, packer, True)[0]
                candidate = UpOnly(DirectUp(probe, packer).eval(), b.ff.net[2]).eval()
            slots.append({"fp16": b.ff, "selective": candidate})
    inputs.clear()
    modes = ["fp16", "selective"]

    def switch(mode):
        for b, options in zip(blocks, slots, strict=True):
            b.ff = options[mode]

    for mode in modes:
        switch(mode)
        generate(pipe, warmup, plan["settings"])
    records, images = [], []
    orders = [modes, modes[::-1]] * (len(items) // 2)
    np.random.default_rng(105).shuffle(orders)
    for item, order in zip(items, orders, strict=True):
        row = {**item, "order": order}
        group = {}
        for mode in order:
            switch(mode)
            torch.cuda.synchronize()
            start = time.perf_counter()
            tensor = generate(pipe, item, plan["settings"])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not torch.isfinite(tensor).all():
                raise ValueError("Nonfinite image")
            pixels = (tensor[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
            group[mode] = pixels
            row[mode] = {"seconds": elapsed, "rgb_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}
        records.append(row)
        images.append(group)
        if len(images) % 10 == 0:
            print("Pairs", len(images), flush=True)
    evaluate_clip(records, images, modes, args.model.parent / "metric_models/clip")
    cats = [r["category"] for r in records]
    summary = {
        "saving_ms": bootstrap([(r["fp16"]["seconds"] - r["selective"]["seconds"]) * 1000 for r in records], cats),
        "clip_delta": bootstrap([r["selective"]["clip"] - r["fp16"]["clip"] for r in records], cats),
    }
    report = {
        "status": "complete",
        "gpu": torch.cuda.get_device_name(),
        "settings": plan["settings"],
        "plan_sha256": fingerprint(plan),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "selection_prompt": warmup["id"],
        "selected_down": selected,
        "records": records,
        "summary": summary,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main(arguments())
