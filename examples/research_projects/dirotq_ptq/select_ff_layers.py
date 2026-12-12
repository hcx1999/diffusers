"""Select down projections by measured latency and the change in PixArt's guided noise prediction."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from benchmark_epilogue import measure
from benchmark_ff_down import make_ffn
from benchmark_rotation import arguments
from calibration import tree_to
from native_int4 import load_packer
from reference import load_reference
from safetensors import safe_open
from screening_plan import fingerprint


def prepare(args, model, plan):
    meta = json.loads((args.calibration / "run.json").read_text())
    cache = torch.load(
        args.teacher_cache.parent / "rotation_hessians_128_v1.pt", map_location="cpu", weights_only=True
    )
    if (
        not meta["checkpoint_probe_exact"]
        or meta["plan_sha256"] != fingerprint(plan)
        or cache["plan"] != fingerprint(plan)
    ):
        raise ValueError("Checkpoint mismatch")
    teacher = torch.load(args.teacher_cache, map_location="cpu", mmap=True, weights_only=True)
    key = fingerprint(
        {
            "model": plan["model_revision"],
            "settings": plan["settings"],
            "calibration": plan["calibration"],
            "dtype": "float16",
            "tf32": False,
        }
    )
    if key != teacher["fingerprint"] or len(teacher["states"]) != 2560:
        raise ValueError("Teacher inputs do not correspond to this model and plan")
    reference = load_reference(args.reference)
    packer = load_packer(args.reference)
    blocks = model.transformer_blocks
    if len(blocks) != 28:
        raise ValueError("Expected 28 PixArt blocks")
    samples = {}
    handles = [
        block.ff.register_forward_pre_hook(
            lambda module, values, i=i: samples.update({i: values[0].detach().contiguous().clone()})
        )
        for i, block in enumerate(blocks)
    ]
    a, k = teacher["states"][0]
    try:
        model(*tree_to(a, "cuda"), **tree_to(k, "cuda"))
    finally:
        for hook in handles:
            hook.remove()
    slots = []
    with safe_open(str(args.calibration / "integer_codes/codes.safetensors"), framework="pt", device="cuda") as source:
        for i, block in enumerate(blocks):
            versions, _ = make_ffn(i, block.ff, cache, source, reference, packer, samples[i])
            slots.append(versions)
    return slots, samples, teacher["states"]


def switch(model, slots, selected):
    for i, block in enumerate(model.transformer_blocks):
        mode = "fp16" if selected is None else ("both" if i in selected else "up")
        block.ff = slots[i][mode]


def predict(model, state, guidance):
    a, k = state
    prediction = model(*a, **k)[0]
    if prediction.shape[:2] != (2, 8):
        raise ValueError("Unexpected PixArt CFG dimensions")
    negative, positive = prediction.chunk(2)
    guided = negative + guidance * (positive - negative)
    return guided[:, :4].float()


def relative_mse(actual, target):
    return (actual - target).square().mean() / target.square().mean().clamp_min(1e-12)


def probe_states(states, prompts, steps):
    return [
        (tree_to(states[20 * p + t][0], "cuda"), tree_to(states[20 * p + t][1], "cuda"))
        for p in prompts
        for t in steps
    ]


def score(model, slots, choice, states, targets, guidance):
    switch(model, slots, choice)
    losses = torch.stack([relative_mse(predict(model, s, guidance), y) for s, y in zip(states, targets, strict=True)])
    if not torch.isfinite(losses).all():
        raise ValueError("Nonfinite denoising score")
    return losses.cpu().tolist()


def choose(profiles, candidates, fixed):
    gains = [p["saving_ms"] for p in profiles]
    ranked = sorted(
        (i for i, g in enumerate(gains) if g > 0), key=lambda i: np.mean(profiles[i]["marginal_mse"]) / gains[i]
    )
    choices = [sorted(ranked[:n]) for n in range(len(ranked) + 1)]
    if fixed not in choices:
        choices.append(fixed)
    for layers in choices:
        losses = candidates(layers)
        yield {
            "layers": layers,
            "estimated_saving_ms": float(sum(gains[i] for i in layers)),
            "mse": float(np.mean(losses)),
            "per_state_mse": losses,
        }


@torch.no_grad()
def main(args):
    from diffusers import PixArtTransformer2DModel

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    plan = json.loads((args.calibration.parent / "plan.json").read_text())
    prior = json.loads(args.output.with_name("ff_selective.json").read_text())
    if prior["plan_sha256"] != fingerprint(plan) or prior["status"] != "complete":
        raise ValueError("Previous selection does not match the experiment")
    fixed = prior["selected_down"]
    if len(set(fixed)) != 14 or not set(fixed) <= set(range(28)):
        raise ValueError("Invalid baseline selection")
    model = (
        PixArtTransformer2DModel.from_pretrained(
            args.model / "transformer", torch_dtype=torch.float16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    model.fuse_qkv_projections()
    start = time.perf_counter()
    slots, samples, teacher = prepare(args, model, plan)
    torch.cuda.synchronize()
    prepared = time.perf_counter()
    guidance = plan["settings"]["guidance_scale"]
    rank_prompts = [1, 33, 65, 97]
    validation_prompts = [8, 40, 72, 104]
    rank_steps = [0, 6, 13, 19]
    validation_steps = [1, 5, 10, 15, 18]
    rank_states = probe_states(teacher, rank_prompts, rank_steps)
    validation = probe_states(teacher, validation_prompts, validation_steps)
    switch(model, slots, None)
    targets = [predict(model, state, guidance) for state in validation]
    switch(model, slots, [])
    reference = [predict(model, state, guidance) for state in rank_states]
    profiles = []
    for i, versions in enumerate(slots):
        x = samples[i]
        timing = measure({name: lambda fn=fn: fn(x) for name, fn in versions.items()}, loops=5, repeats=25)
        gain = timing["up"]["median_ms"] - timing["both"]["median_ms"]
        losses = score(model, slots, [i], rank_states, reference, guidance)
        profiles.append({"index": i, "saving_ms": gain, "timing": timing, "marginal_mse": losses})
        if (i + 1) % 7 == 0:
            print("Profiled", i + 1, flush=True)
    profiled = time.perf_counter()

    def validate(layers):
        return score(model, slots, layers, validation, targets, guidance)

    candidates = list(choose(profiles, validate, fixed))
    budget = next(c["mse"] for c in candidates if c["layers"] == fixed)
    selected = max((c for c in candidates if c["mse"] <= budget), key=lambda c: (c["estimated_saving_ms"], -c["mse"]))
    error_only = sorted(
        sorted(range(28), key=lambda i: np.mean(profiles[i]["marginal_mse"]))[: len(selected["layers"])]
    )
    prior_errors = json.loads(args.output.with_name("ff_down.json").read_text())["checks"]
    local = sorted(
        sorted(range(28), key=lambda i: prior_errors[i]["vs_fp16_down"]["relative_rmse"])[: len(selected["layers"])]
    )
    report = {
        "status": "complete",
        "plan_sha256": fingerprint(plan),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "fixed": fixed,
        "selected": selected,
        "budget": budget,
        "matched_local": local,
        "matched_error_only": error_only,
        "rank_prompts": rank_prompts,
        "rank_steps": rank_steps,
        "validation_prompts": validation_prompts,
        "validation_steps": validation_steps,
        "profiles": profiles,
        "candidates": candidates,
        "timing_s": {
            "setup": prepared - start,
            "profile": profiled - prepared,
            "search": time.perf_counter() - profiled,
        },
        "source_sha256": {
            n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
            for n in [
                "select_ff_layers.py",
                "benchmark_ff_down.py",
                "benchmark_rotation.py",
                "benchmark_rotation_pipeline.py",
                "benchmark_epilogue.py",
                "native_int4.py",
                "fused_activation.py",
            ]
        },
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        "Selection",
        selected["layers"],
        "mse",
        selected["mse"],
        "budget",
        budget,
        "local",
        local,
        "error only",
        error_only,
        flush=True,
    )


if __name__ == "__main__":
    main(arguments())
