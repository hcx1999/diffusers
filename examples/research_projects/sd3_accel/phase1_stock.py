"""Bounded stock SD3 step/shift controls; no CFG or cache modifications.

Launch in the run.sh environment on the completed Phase 0 GPU. --plan is CPU-only.
"""

import argparse
import hashlib
import json
import math
import os
import random
import signal
import time
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parent
STEPS = (28, 24, 20, 18, 16, 14, 12, 10, 8)
SHIFT_STEPS = (20, 16, 14, 10, 8)
SHIFTS = (1.5, 2.0, 3.0, 4.0, 5.0)
CLIP_TOLERANCE = 0.3


def read_json(path):
    return json.loads(Path(path).read_text())


def method(steps, shift=3.0):
    return {"name": f"stock_s{steps}_shift{shift:g}", "steps": steps, "shift": float(shift)}


def experiment_plan():
    return {
        "stock": [method(n) for n in STEPS],
        "coarse": [method(n, s) for n in SHIFT_STEPS for s in SHIFTS],
        "coarse_prompts": 8,
        "refinement_prompts": 48,
        "validation_prompts": 120,
        "clip_tolerance_points": CLIP_TOLERANCE,
        "selection": "highest HPS within same-step CLIP >= default - 0.3; require HPS improvement",
        "validation": "all nine default shifts plus each independently refined nonneutral winner",
    }


def prerequisite(phase0, probes):
    baseline_meta = read_json(phase0 / "metadata.json")
    probe_meta = read_json(probes / "metadata.json")
    terminal = {"complete", "interrupted", "timed_out"}
    if baseline_meta.get("status") not in terminal or baseline_meta.get("phase0") != "complete":
        raise ValueError("Phase 0 must have finished with a complete baseline and quality results")
    if probe_meta.get("status") not in terminal:
        raise ValueError("Phase 0.5 is still running or failed; refusing Phase 1")
    timeout = probe_meta.get("stage") in {"both", "probes"} and (
        (
            probe_meta.get("status") in {"interrupted", "timed_out"}
            and any(word in str(probe_meta.get("error", "")).lower() for word in ("budget", "timeout", "timed out"))
        )
        or (
            probe_meta.get("phase0_5") == "timed_out"
            and any(
                word in str(probe_meta.get("phase0_5_error", "")).lower()
                for word in ("budget", "timeout", "timed out")
            )
        )
    )
    if probe_meta.get("phase0_5") != "complete" and not timeout:
        raise ValueError("Phase 0.5 must be complete or explicitly timed out")
    rows = read_json(phase0 / "baseline_summary.json")
    baseline = {r["mode"]: r for r in rows}
    if set(baseline) != {"eager", "compiled"}:
        raise ValueError("Missing original Eager/Compiled controls")
    for row in baseline.values():
        if row.get("timed_compile_changes") != 0 or not math.isfinite(row["mean_ms"]) or row["mean_ms"] <= 0:
            raise ValueError("Original Phase 0 timing is incomplete or contains compilation")
    env = read_json(phase0 / "environment.json")
    probe_env = read_json(probes / "environment.json")
    for key in ("cuda_visible_devices", "versions", "torch_cuda", "git_sha"):
        if env.get(key) != probe_env.get(key):
            raise ValueError(f"Phase 0/0.5 environments differ at {key}")
    return baseline_meta, probe_meta, baseline, env


def select_shift(scores, steps):
    default = scores[method(steps)["name"]]
    eligible = [
        method(steps, shift)
        for shift in SHIFTS
        if shift != 3.0
        and method(steps, shift)["name"] in scores
        and scores[method(steps, shift)["name"]]["clipscore"] >= default["clipscore"] - CLIP_TOLERANCE
        and scores[method(steps, shift)["name"]]["hpsv2_1"] > default["hpsv2_1"]
    ]
    return max(eligible, key=lambda m: (scores[m["name"]]["hpsv2_1"], -m["shift"])) if eligible else None


def append_search(out, stage, cases, methods, scores):
    with (out / "search.jsonl").open("a") as log:
        for m in methods:
            log.write(
                json.dumps(
                    {
                        **m,
                        "status": "complete",
                        "stage": stage.name,
                        "prompt_count": len(cases),
                        "prompts": cases,
                        **scores[m["name"]],
                        "raw_calls": str((stage / "calls.jsonl").resolve()),
                        "raw_quality": str((stage / "quality.csv").resolve()),
                        "images": str((stage / "images" / m["name"]).resolve()),
                    }
                )
                + "\n"
            )


class Deadline:
    def __init__(self, seconds):
        self.ends = time.monotonic() + seconds

    def check(self):
        if time.monotonic() >= self.ends:
            raise TimeoutError("Phase 1 stock one-hour budget reached")


def calibration_quality(stage, cases, methods, check):
    """Use unchanged project HPS/CLIP on sDCI; sDCI has no MJHQ references."""
    import gc

    import torch
    from data_quality import _historical_import
    from PIL import Image
    from sd3_runtime import write_csv, write_json

    metrics = _historical_import("fp16_metrics").FewStepMetrics()
    rows = []
    try:
        with torch.inference_mode():
            for case in cases:
                check()
                text = metrics.text_features([case["prompt"]])
                images = []
                for m in methods:
                    with Image.open(stage / "images" / m["name"] / f"{case['id']}.png") as img:
                        images.append(img.convert("RGB"))
                scores = metrics.score(images, text.expand(len(images), -1))
                for m, score in zip(methods, scores):
                    values = {key: float(score[key]) for key in ("clipscore", "hpsv2_1")}
                    if not all(math.isfinite(value) for value in values.values()):
                        raise ValueError("Non-finite calibration quality")
                    rows.append({"case": case["id"], "seed": case["seed"], "method": m["name"], **values})
                write_csv(stage / "quality.csv", rows)
        summary = {
            m["name"]: {
                key: sum(r[key] for r in rows if r["method"] == m["name"]) / len(cases)
                for key in ("clipscore", "hpsv2_1")
            }
            for m in methods
        }
        write_json(stage / "quality_summary.json", summary)
        return summary
    finally:
        del metrics
        gc.collect()
        torch.cuda.empty_cache()


def load_validation_calls(stage, cases, methods):
    from PIL import Image

    case_by_id = {case["id"]: case for case in cases}
    method_by_name = {method["name"]: method for method in methods}
    seen, saved = set(), {}
    with (stage / "calls.jsonl").open() as log:
        for line in log:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            key = (row["case"], row["method"])
            if key in seen:
                raise ValueError(f"Duplicate validation record {key}")
            seen.add(key)
            case, method = case_by_id[key[0]], method_by_name[key[1]]
            if (row["seed"], row["steps"], row["shift"]) != (case["seed"], method["steps"], method["shift"]):
                raise ValueError(f"Validation sample or configuration changed {key}")
            if row["compiler_delta"] or not all(
                math.isfinite(row[name]) and row[name] > 0 for name in ("latency_ms", "peak_mib")
            ):
                raise ValueError(f"Invalid timed validation record {key}")
            path = stage / "images" / key[1] / f"{key[0]}.png"
            if not path.is_file():
                continue
            with Image.open(path) as image:
                if hashlib.sha256(image.tobytes()).hexdigest() != row["pixel_sha256"]:
                    raise ValueError(f"Validation pixel hash changed {key}")
            saved[key] = row
    return saved


def generate(pipe, config, cases, methods, stage, guard, deadline, scheduler_config, reuse=None, replay=None):
    import torch
    from diagnose import compiler_counters
    from sd3_runtime import compiler_activity, generation_kwargs, summarize, write_csv, write_json

    from diffusers import FlowMatchEulerDiscreteScheduler

    stage.mkdir(parents=True, exist_ok=False)
    records = []
    warmups = []
    for m in methods:
        (stage / "images" / m["name"]).mkdir(parents=True)
    previous = load_validation_calls(replay, cases, methods) if replay is not None else {}
    if replay is not None:
        print(
            f"Validation checkpoint verified {len(previous)} pairs, {len(cases) * len(methods) - len(previous)} remaining",
            flush=True,
        )
    schedulers = {}
    for m in methods:
        # Reconstruct, rather than set_shift: __init__ initializes sigma_min using shift.
        schedulers[m["name"]] = FlowMatchEulerDiscreteScheduler.from_config(scheduler_config, shift=m["shift"])
        pipe.scheduler = schedulers[m["name"]]
        before = compiler_counters()
        start = time.monotonic()
        for _ in range(config["warmup"]):
            deadline.check()
            guard()
            pipe(**generation_kwargs(config, cases[0], num_inference_steps=m["steps"]))
            torch.cuda.synchronize()
            guard()
        warmups.append(
            {
                **m,
                "excluded_s": time.monotonic() - start,
                "compiler_before": before,
                "compiler_after": compiler_counters(),
                "scheduler_config": dict(pipe.scheduler.config),
                "sigma_min": float(pipe.scheduler.sigma_min),
                "sigmas": pipe.scheduler.sigmas.tolist(),
                "timesteps": pipe.scheduler.timesteps.tolist(),
            }
        )
        write_json(stage / "warmup.json", warmups)
    with (stage / "calls.jsonl").open("w") as log:
        rng = random.Random(61202)
        for i, case in enumerate(cases):
            order = list(methods)
            rng.shuffle(order)
            for position, m in enumerate(order):
                target = stage / "images" / m["name"] / f"{case['id']}.png"
                prior = previous.get((case["id"], m["name"]))
                if prior is not None:
                    if prior["position"] != position:
                        raise ValueError(f"Validation method order changed for {case['id']}")
                    target.symlink_to((replay / "images" / m["name"] / target.name).resolve())
                    records.append(prior)
                    log.write(json.dumps(prior) + "\n")
                    log.flush()
                    continue
                earlier = None if reuse is None else reuse / "images" / m["name"] / target.name
                if earlier is not None and earlier.is_file():
                    target.symlink_to(earlier.resolve())
                    continue
                deadline.check()
                guard()
                pipe.scheduler = schedulers[m["name"]]
                kwargs = generation_kwargs(config, case, num_inference_steps=m["steps"])
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = compiler_counters()
                start = time.perf_counter_ns()
                image = pipe(**kwargs).images[0]
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns() - start) / 1e6
                after = compiler_counters()
                guard()
                delta = compiler_activity(before, after)
                row = {
                    "method": m["name"],
                    "steps": m["steps"],
                    "shift": m["shift"],
                    "case": case["id"],
                    "seed": case["seed"],
                    "position": position,
                    "latency_ms": elapsed,
                    "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
                    "compiler_delta": delta,
                    "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                }
                log.write(json.dumps(row) + "\n")
                log.flush()
                records.append(row)
                temporary = target.with_suffix(".pending")
                image.save(temporary, format="PNG")
                temporary.replace(target)
                del image
                if delta:
                    raise RuntimeError(f"Timed compilation in {m['name']}: {delta}; partial results retained")
            print(f"{stage.name}: {i + 1}/{len(cases)}", flush=True)
    stats = []
    for m in methods:
        subset = [r for r in records if r["method"] == m["name"]]
        if subset:
            stats.append(
                {
                    **m,
                    **summarize([r["latency_ms"] for r in subset]),
                    "peak_mib": max(r["peak_mib"] for r in subset),
                    "reused_images": len(cases) - len(subset) + sum(k[1] == m["name"] for k in previous),
                }
            )
    if stats:
        write_csv(stage / "latency.csv", stats)
    return stats


def on_timeout(_signal, _frame):
    raise TimeoutError("Phase 1 stock one-hour budget reached")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase0", type=Path)
    parser.add_argument("--phase0-5", dest="probes", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume-validation-from", type=Path)
    parser.add_argument("--budget-seconds", type=int, default=3600)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.plan:
        print(json.dumps(experiment_plan(), indent=2))
        return
    if args.phase0 is None or args.probes is None or args.output is None:
        parser.error("--phase0, --phase0-5 and --output are required")
    if not 1 <= args.budget_seconds <= 3600:
        parser.error("--budget-seconds must be in [1,3600]")
    phase0, probes = args.phase0.resolve(), args.probes.resolve()
    baseline_meta, probe_meta, original, env0 = prerequisite(phase0, probes)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != env0["cuda_visible_devices"]:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to the original Phase 0 GPU UUID")
    config = read_json(ROOT / "config.json")
    if config != baseline_meta["config"] or config != probe_meta["config"]:
        raise ValueError("Configuration changed since Phase 0/0.5")
    prep = ROOT / "outputs" / "preparation"
    manifest = read_json(prep / "manifest.json")
    if len(manifest["calibration"]) != 48 or len(manifest["validation"]) != 120:
        raise ValueError("Require locked 48 sDCI calibration and 120 MJHQ validation prompts")
    if manifest != read_json(phase0 / "dataset_manifest.json"):
        raise ValueError("Preparation manifest changed since Phase 0")
    resume = args.resume_validation_from.resolve() if args.resume_validation_from else None
    if resume is not None:
        prior = read_json(resume / "metadata.json")
        if (
            prior["status"] not in ("timed_out", "interrupted", "cancelled")
            or prior["config"] != config
            or Path(prior["phase0"]).resolve() != phase0
            or Path(prior["phase0_5"]).resolve() != probes
            or read_json(resume / "dataset_manifest.json") != manifest
        ):
            raise ValueError("Phase 1 checkpoint is incomplete or differs from this experiment")
        frozen_record = read_json(resume / "frozen_methods.json")
        if (
            frozen_record["validation_ids"] != [c["id"] for c in manifest["validation"]]
            or frozen_record["selection_split"] != "calibration"
        ):
            raise ValueError("Frozen validation selection differs from the manifest")
        if read_json(resume / "compiled_options.json") != read_json(phase0 / "compiled_options.json"):
            raise ValueError("Validation checkpoint compiler options differ from Phase 0")

    # GPU imports and context creation happen only after all prerequisite checks.
    import shutil

    import torch
    from data_quality import score_saved_images
    from protocol import GPUContentionError
    from sd3_runtime import claim_idle_gpu, load_pipeline, write_csv, write_json

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "status": "running",
        "phase": "1_stock",
        "config": config,
        "plan": experiment_plan(),
        "phase0": str(phase0),
        "phase0_5": str(probes),
        "budget_s": args.budget_seconds,
        "validation_frozen_before_scoring": True,
        "compiler_cache": {k: os.environ.get(k) for k in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")},
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), ROOT / "sd3_runtime.py", ROOT / "data_quality.py")
        },
    }
    if resume is not None:
        metadata["resume_validation_from"] = str(resume)
        metadata["prior_gpu_session_seconds"] = prior["gpu_session_seconds"] + prior.get(
            "prior_gpu_session_seconds", 0
        )
    write_json(out / "metadata.json", metadata)
    write_json(out / "dataset_manifest.json", manifest)
    started = time.monotonic()
    deadline = Deadline(args.budget_seconds)
    previous_handler = signal.signal(signal.SIGALRM, on_timeout)
    signal.setitimer(signal.ITIMER_REAL, args.budget_seconds)
    try:
        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        guard, env = claim_idle_gpu()
        for key in ("cuda_visible_devices", "versions", "torch_cuda", "git_sha", "compiler", "thread_env"):
            if env.get(key) != env0.get(key):
                raise ValueError(f"Runtime differs from original Phase 0 at {key}")
        if resume is not None:
            checkpoint_env = read_json(resume / "environment.json")
            for key in ("cuda_visible_devices", "versions", "torch_cuda", "git_sha", "compiler", "thread_env"):
                if env.get(key) != checkpoint_env.get(key):
                    raise ValueError(f"Runtime differs from validation checkpoint at {key}")
        write_json(out / "environment.json", env)
        pipe = load_pipeline(config)
        scheduler_config = dict(pipe.scheduler.config)
        if float(pipe.scheduler.shift) != 3.0 or scheduler_config.get("use_dynamic_shifting", False):
            raise ValueError("Expected pinned static shift=3 scheduler")
        pipe.transformer.compile(mode=config["compile_mode"], fullgraph=config["fullgraph"])
        actual_compile = json.loads(json.dumps(pipe.transformer._compiled_call_impl.get_compiler_config()))
        if actual_compile != read_json(phase0 / "compiled_options.json"):
            raise ValueError("Actual compiler options differ from Phase 0")
        write_json(out / "compiled_options.json", actual_compile)

        def check():
            deadline.check()
            guard()

        if resume is not None:
            frozen = frozen_record["methods"]
            for name in ("frozen_methods.json", "search.jsonl", "search_log.json"):
                shutil.copy2(resume / name, out / name)
        else:
            plan = experiment_plan()
            coarse = out / "shift_coarse8"
            generate(
                pipe, config, manifest["calibration"][:8], plan["coarse"], coarse, guard, deadline, scheduler_config
            )
            scores = calibration_quality(coarse, manifest["calibration"][:8], plan["coarse"], check)
            append_search(out, coarse, manifest["calibration"][:8], plan["coarse"], scores)
            finalists = [candidate for n in SHIFT_STEPS if (candidate := select_shift(scores, n))]
            search = {
                "coarse_scores": scores,
                "coarse_finalists": finalists,
                "clip_tolerance_points": CLIP_TOLERANCE,
                "ranking": "HPS first, same-step default CLIP -0.3 filter, positive HPS improvement required",
            }
            write_json(out / "search_log.json", search)
            winners = []
            if finalists:
                refine_methods = [m for candidate in finalists for m in (method(candidate["steps"]), candidate)]
                refine = out / "shift_refine48"
                generate(
                    pipe,
                    config,
                    manifest["calibration"],
                    refine_methods,
                    refine,
                    guard,
                    deadline,
                    scheduler_config,
                    coarse,
                )
                refined_scores = calibration_quality(refine, manifest["calibration"], refine_methods, check)
                append_search(out, refine, manifest["calibration"], refine_methods, refined_scores)
                winners = [
                    candidate
                    for n in SHIFT_STEPS
                    if method(n)["name"] in refined_scores and (candidate := select_shift(refined_scores, n))
                ]
                search.update(refined_scores=refined_scores, refined_winners=winners)
                write_json(out / "search_log.json", search)
            frozen = plan["stock"] + winners
            write_json(
                out / "frozen_methods.json",
                {
                    "methods": frozen,
                    "selection_split": "calibration",
                    "validation_ids": [c["id"] for c in manifest["validation"]],
                },
            )
        validation = out / "validation120"
        stats = generate(
            pipe,
            config,
            manifest["validation"],
            frozen,
            validation,
            guard,
            deadline,
            scheduler_config,
            replay=resume / "validation120" if resume is not None else None,
        )
        if any(row["count"] != len(manifest["validation"]) for row in stats) or len(stats) != len(frozen):
            raise ValueError("Validation did not produce a complete paired timing table")
        baseline_name = method(28)["name"]
        quality = score_saved_images(
            validation,
            manifest["validation"],
            [m["name"] for m in frozen],
            baseline_name,
            prep / "references" / "validation",
            check,
        )
        current = next(r for r in stats if r["name"] == baseline_name)["mean_ms"]
        results = [
            {
                **row,
                **quality[row["name"]],
                "speedup_vs_validation_stock28": current / row["mean_ms"],
                "speedup_vs_original_eager": original["eager"]["mean_ms"] / row["mean_ms"],
                "speedup_vs_original_compiled": original["compiled"]["mean_ms"] / row["mean_ms"],
                "original_comparison": "same GPU; original12 smoke prompts versus locked120 validation",
            }
            for row in stats
        ]
        write_csv(out / "step_shift_baselines.csv", results)
        write_json(out / "stock_controls.json", results)
        metadata["status"] = "complete"
    except TimeoutError as error:
        metadata.update(status="timed_out", error=str(error), incomplete_results=True)
        raise
    except GPUContentionError as error:
        metadata.update(status="interrupted", error=str(error), incomplete_results=True)
        return 75
    except KeyboardInterrupt:
        metadata.update(status="cancelled", incomplete_results=True)
        raise
    except Exception:
        metadata.update(status="failed", error=traceback.format_exc(), incomplete_results=True)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        metadata["gpu_session_seconds"] = time.monotonic() - started
        write_json(out / "metadata.json", metadata)


if __name__ == "__main__":
    raise SystemExit(main())
