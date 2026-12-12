"""Refine the original FFN assignment on calibration states before scoring frozen variants."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from benchmark_rotation import arguments
from screening_plan import fingerprint
from select_ff_layers import predict, prepare, probe_states, score, switch

from diffusers import PixArtTransformer2DModel


@torch.no_grad()
def main(args):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prior = json.loads(args.output.with_name("auto_select.json").read_text())
    plan = json.loads((args.calibration.parent / "plan.json").read_text())
    if prior["plan_sha256"] != fingerprint(plan) or prior["status"] != "complete":
        raise ValueError("Selection mismatch")
    for name, digest in prior["source_sha256"].items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed source: {name}")
    start = time.perf_counter()
    model = (
        PixArtTransformer2DModel.from_pretrained(
            args.model / "transformer", torch_dtype=torch.float16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    model.fuse_qkv_projections()
    slots, samples, teacher = prepare(args, model, plan)
    del samples
    guidance = plan["settings"]["guidance_scale"]
    prompts = [5, 59]
    steps = [4, 14]
    search = probe_states(teacher, prompts, steps)
    validation = probe_states(teacher, prior["validation_prompts"], prior["validation_steps"])
    switch(model, slots, None)
    targets = [predict(model, s, guidance) for s in search]
    val_targets = [predict(model, s, guidance) for s in validation]
    gains = np.array([p["saving_ms"] for p in prior["profiles"]])
    fixed = prior["fixed"]
    before = score(model, slots, fixed, validation, val_targets, guidance)
    budget = min(float(np.mean(before)), prior["budget"])
    print("Baseline: prior, repeat, stricter limit", prior["budget"], float(np.mean(before)), budget, flush=True)
    scores = {}

    def loss(layers):
        key = tuple(sorted(layers))
        if key not in scores:
            scores[key] = float(np.mean(score(model, slots, key, search, targets, guidance)))
        return scores[key]

    def grow(layers):
        remaining = [i for i in range(28) if i not in layers and gains[i] > 0]
        current = loss(layers)
        added = min(remaining, key=lambda i: (loss(layers + [i]) - current) / gains[i])
        return sorted(layers + [added])

    # Try starting from the incumbent and from a smaller subset after removing two costly layers.
    reduced = fixed.copy()
    for _ in range(2):
        drops = [[i for i in reduced if i != j] for j in reduced]
        reduced = min(drops, key=loss)
    candidates = [fixed]
    for seed in [fixed, reduced]:
        current = seed
        while len(current) < 28 and any(i not in current and gains[i] > 0 for i in range(28)):
            current = grow(current)
            if len(current) >= 14 and current not in candidates:
                candidates.append(current)
            if len(current) >= 16 and loss(current) > 1.15 * loss(fixed):
                break
        print("Path", seed, "end", len(current), "evaluations", len(scores), flush=True)
    local = json.loads(args.output.with_name("ff_down.json").read_text())["checks"]
    local_order = sorted(range(28), key=lambda i: local[i]["vs_fp16_down"]["relative_rmse"])
    for n in range(15, 29):
        alternative = sorted(local_order[:n])
        if alternative not in candidates:
            candidates.append(alternative)
    validated = []
    for layers in candidates:
        errors = score(model, slots, layers, validation, val_targets, guidance)
        validated.append(
            {
                "layers": layers,
                "mse": float(np.mean(errors)),
                "per_state_mse": errors,
                "estimated_saving_ms": float(gains[layers].sum()),
            }
        )
    print("Baseline after search", validated[0]["mse"], flush=True)
    if not np.allclose(before, validated[0]["per_state_mse"], rtol=0.001, atol=1e-8):
        raise ValueError("Unstable fixed policy within the same model instance")
    budget = min(budget, validated[0]["mse"])
    best = max(
        (c for c in validated if c["mse"] <= budget),
        key=lambda c: (c["estimated_saving_ms"], -c["mse"]),
        default=validated[0],
    )
    n = len(best["layers"])
    report = {
        **prior,
        "budget": budget,
        "original_budget": prior["budget"],
        "fixed_before": before,
        "fallback_to_fixed": best["mse"] > budget,
        "selected": best,
        "matched_local": sorted(local_order[:n]),
        "matched_error_only": sorted(
            sorted(range(28), key=lambda i: np.mean(prior["profiles"][i]["marginal_mse"]))[:n]
        ),
        "refined": validated,
        "search_prompts": prompts,
        "search_steps": steps,
        "search_scores": [{"layers": list(k), "mse": v} for k, v in scores.items()],
        "refine_seconds_including_load": time.perf_counter() - start,
    }
    report["source_sha256"][Path(__file__).name] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(
        "Selected",
        best["layers"],
        best["mse"],
        "budget",
        report["budget"],
        "local",
        report["matched_local"],
        "error_only",
        report["matched_error_only"],
        flush=True,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(arguments())
