"""SD3 single-image CFG and cache pilots, with measured batch and block counts."""

import argparse
import gc
import hashlib
import json
import os
import random
import signal
import time
import traceback
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from data_quality import score_saved_images
from diagnose import compiler_counters
from phase1_stock import Deadline, calibration_quality, read_json
from probe_interfaces import _count_compute, _isolated_hooks
from protocol import GPUContentionError
from sd3_runtime import (
    claim_idle_gpu,
    compiler_activity,
    generation_kwargs,
    load_pipeline,
    summarize,
    write_csv,
    write_json,
)

from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.callbacks import SD3CFGCutoffCallback
from diffusers.hooks import TaylorSeerCacheConfig, apply_taylorseer_cache
from diffusers.models.cache_utils import CacheMixin


ROOT = Path(__file__).resolve().parent
BASE20 = "compiled_s20_shift4"
BASE28 = "compiled_s28_shift3"


class GuidanceReuse:
    """Reuse the last true CFG direction while forwarding only the conditional batch."""

    batch_inputs = ("hidden_states", "timestep", "encoder_hidden_states", "pooled_projections")

    def __init__(self, model, interval, prefix, steps, scale):
        self.model = model
        self.interval = interval
        self.prefix = prefix
        self.steps = steps
        self.scale = scale
        self.direction = None
        self.last_full = None
        self.batches = []

    def __call__(self, **kwargs):
        step = len(self.batches)
        if kwargs.get("return_dict") is not False or any(kwargs[key].shape[0] != 2 for key in self.batch_inputs):
            raise ValueError("Direction reuse expects the stock SD3 batch of one unconditional and conditional input")
        if kwargs.get("joint_attention_kwargs"):
            raise ValueError("Direction reuse pilot expects stock attention without additional conditions")
        refresh = (
            self.direction is None
            or step < self.prefix
            or step - self.last_full >= self.interval
            or step == self.steps - 1
        )
        if refresh:
            self.batches.append(2)
            output = self.model(**kwargs)
            uncond, cond = output[0].chunk(2)
            self.direction = cond - uncond
            self.last_full = step
            return output
        self.batches.append(1)
        inputs = {**kwargs, **{key: kwargs[key][-1:] for key in self.batch_inputs}}
        cond = self.model(**inputs)[0]
        approx = cond + (self.scale - 1.0) * self.direction
        # The unchanged pipeline's outer CFG mix returns approx when both entries equal approx.
        return (torch.cat((approx, approx), dim=0),)


def candidate(name, family="stock", value=None, steps=20, shift=4.0, mode="compiled"):
    return {"name": name, "family": family, "value": value, "steps": steps, "shift": shift, "mode": mode}


def candidates():
    return [
        candidate(BASE20),
        candidate("eager_s20_shift4", mode="eager"),
        *[candidate(f"cfg_cutoff_{n}", "cutoff", n) for n in (10, 12, 14)],
        *[candidate(f"cfg_reuse_{n}", "reuse", n) for n in (2, 3, 4)],
        *[candidate(f"sd3_fbc_{t:g}", "first_block_cache", t, mode="eager") for t in (0.05, 0.10, 0.15)],
        *[candidate(f"taylorseer_{n}", "taylorseer", n, mode="eager") for n in (2, 3)],
    ]


@contextmanager
def activate(pipe, config, method, case, compiled, schedulers):
    transformer = pipe.transformer
    pipe.scheduler = schedulers[method["name"]]
    family = method["family"]
    cutoff = {}
    with ExitStack() as stack:
        impl = compiled if method["mode"] == "compiled" else None
        stack.enter_context(patch.object(transformer, "_compiled_call_impl", impl))
        target = "_compiled_call_impl" if impl is not None else "_call_impl"
        raw = getattr(transformer, target)
        if family == "first_block_cache":
            from sd3_fbc import sd3_first_block_cache

            stack.enter_context(sd3_first_block_cache(transformer, threshold=method["value"]))
        elif family == "taylorseer":
            stack.enter_context(_isolated_hooks(transformer))
            apply_taylorseer_cache(
                transformer,
                TaylorSeerCacheConfig(
                    cache_interval=method["value"],
                    disable_cache_before_step=3,
                    disable_cache_after_step=method["steps"] - 2,
                    max_order=1,
                    taylor_factors_dtype=torch.float16,
                ),
            )
            stack.enter_context(CacheMixin.cache_context(transformer, "cond"))
        elif family == "cutoff":
            cutoff["callback_on_step_end"] = SD3CFGCutoffCallback(
                cutoff_step_ratio=None, cutoff_step_index=method["value"] - 1
            )
        batches = []
        if family == "reuse":
            track = GuidanceReuse(raw, method["value"], 4, method["steps"], config["guidance_scale"])
            batches = track.batches
        else:

            def track(**kwargs):
                batches.append(int(kwargs["hidden_states"].shape[0]))
                return raw(**kwargs)

        stack.enter_context(patch.object(transformer, target, track))
        kwargs = generation_kwargs(config, case, num_inference_steps=method["steps"], **cutoff)
        yield kwargs, batches


def infer(pipe, config, method, case, compiled, schedulers, check, count=False):
    check()
    with activate(pipe, config, method, case, compiled, schedulers) as (kwargs, batches):
        collect = _count_compute(pipe.transformer) if count and method["mode"] == "eager" else nullcontext({})
        with collect as counters:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = compiler_counters()
            started = time.perf_counter()
            image = pipe(**kwargs).images[0]
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) * 1000
            peak = torch.cuda.max_memory_allocated() / 2**20
            delta = compiler_activity(before, compiler_counters())
    check()
    if len(batches) != method["steps"] or any(batch not in (1, 2) for batch in batches):
        raise RuntimeError(f"Unexpected SD3 batch trace {batches}")
    if method["family"] == "cutoff" and batches != ([2] * method["value"] + [1] * (method["steps"] - method["value"])):
        raise RuntimeError(f"CFG cutoff failed to switch real batch size {batches}")
    if method["family"] == "reuse" and 1 not in batches:
        raise RuntimeError("Direction reuse never ran the conditional-only batch")
    row = {
        "method": method["name"],
        "case": case["id"],
        "seed": case["seed"],
        "steps": method["steps"],
        "latency_ms": elapsed,
        "peak_mib": peak,
        "transformer_batches": batches,
        "conditional_evaluations": len(batches),
        "unconditional_evaluations": batches.count(2),
        "compiler_delta": delta,
    }
    if count:
        row["compute_counts"] = dict(counters)
    return image, row


def prior_call(path, target, method, case):
    row = read_json(path)
    if (row["method"], row["case"], row["seed"], row["steps"]) != (
        method["name"],
        case["id"],
        case["seed"],
        method["steps"],
    ):
        raise ValueError(f"Checkpoint identity differs at {path}")
    from PIL import Image

    with Image.open(target) as im:
        sha = hashlib.sha256(im.tobytes()).hexdigest()
    if sha != row["pixel_sha256"]:
        raise ValueError(f"Checkpoint pixels differ at {target}")
    return row


def measure(
    pipe, config, methods, cases, stage, compiled, scheduler_config, check, reject_unsteady=False, preserve_order=False
):
    stage.mkdir(exist_ok=True)
    spec = {"methods": methods, "cases": cases}
    spec_path = stage / "stage_spec.json"
    if spec_path.exists() and read_json(spec_path) != spec:
        raise ValueError("Saved comparison configuration changed")
    write_json(spec_path, spec)
    rejected_path = stage / "rejected.json"
    rejected = read_json(rejected_path) if rejected_path.exists() else {}
    schedulers = {
        m["name"]: FlowMatchEulerDiscreteScheduler.from_config(scheduler_config, shift=m["shift"]) for m in methods
    }
    records = {m["name"]: [] for m in methods}
    warmed = set()
    rng = random.Random(20261202)
    for i, case in enumerate(cases):
        order = list(methods)
        if preserve_order:
            if i % 2:
                order.reverse()
        else:
            rng.shuffle(order)
        for position, method in enumerate(order):
            name = method["name"]
            if name in rejected:
                continue
            raw = stage / "calls" / name / f"{case['id']}.json"
            image_path = stage / "images" / name / f"{case['id']}.png"
            if raw.is_file():
                row = prior_call(raw, image_path, method, case)
                if row["position"] != position or row["compiler_delta"]:
                    raise ValueError(f"Checkpoint schedule or compilation changed at {raw}")
                records[name].append(row)
                continue
            raw.parent.mkdir(parents=True, exist_ok=True)
            image_path.parent.mkdir(parents=True, exist_ok=True)
            if name not in warmed:
                try:
                    for repeat in range(config["warmup"]):
                        _, audit = infer(
                            pipe, config, method, cases[0], compiled, schedulers, check, count=repeat == 0
                        )
                        if repeat == 0:
                            write_json(stage / f"compute_{name}.json", audit)
                except (GPUContentionError, TimeoutError):
                    raise
                except (RuntimeError, ValueError, TypeError) as exc:
                    if method["family"] == "stock" or "out of memory" in str(exc).lower():
                        raise
                    rejected[name] = f"{type(exc).__name__}: {exc}"
                    write_json(rejected_path, rejected)
                    continue
                warmed.add(name)
            image, row = infer(pipe, config, method, case, compiled, schedulers, check)
            row["position"] = position
            row["pixel_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
            pending = image_path.with_suffix(".pending")
            image.save(pending, format="PNG")
            pending.replace(image_path)
            write_json(raw, row)
            records[name].append(row)
            if row["compiler_delta"]:
                if reject_unsteady and method["family"] != "stock":
                    rejected[name] = f"Timed compilation after warmup: {row['compiler_delta']}"
                    write_json(rejected_path, rejected)
                    print(f"Rejected {name}: {rejected[name]}", flush=True)
                    continue
                raise RuntimeError(f"Unexpected timed compilation in {name}, saved raw record")
        print(f"{stage.name}: {i + 1}/{len(cases)}", flush=True)
    rows = []
    with (stage / "calls.jsonl").open("w") as log:
        for m in methods:
            observed = records[m["name"]]
            for row in observed:
                log.write(json.dumps(row) + "\n")
            if m["name"] not in rejected:
                if len(observed) != len(cases):
                    raise ValueError(f"Incomplete method {m['name']}")
                rows.append(
                    {
                        **m,
                        **summarize([r["latency_ms"] for r in observed]),
                        "peak_mib": max(r["peak_mib"] for r in observed),
                        "conditional_calls": observed[0]["conditional_evaluations"],
                        "unconditional_calls": observed[0]["unconditional_evaluations"],
                    }
                )
    write_csv(stage / "latency.csv", rows)
    return rows


def choose_pilots(rows):
    baseline = next(row for row in rows if row["name"] == BASE20)
    winners = []
    for family in ("cutoff", "reuse", "first_block_cache", "taylorseer"):
        options = [
            r
            for r in rows
            if r["family"] == family
            and r["mean_ms"] < baseline["mean_ms"] * 0.97
            and r["clipscore"] >= baseline["clipscore"] - 0.5
            and r["hpsv2_1"] >= baseline["hpsv2_1"] * 0.97
        ]
        if options:
            winners.append(max(options, key=lambda r: (r["hpsv2_1"], -r["mean_ms"])))
    return winners


def validation_methods(winners, phase1):
    methods = [candidate(BASE28, steps=28, shift=3.0), candidate(BASE20)]
    controls = [r for r in read_json(phase1 / "stock_controls.json") if r["steps"] < 20]
    for row in winners:
        matched = min(controls, key=lambda r: abs(r["mean_ms"] - row["mean_ms"]))
        methods.append(candidate(matched["name"], steps=matched["steps"], shift=matched["shift"]))
        methods.append({k: row[k] for k in candidate("template")})
    return list({m["name"]: m for m in methods}.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=int, default=3600)
    args = parser.parse_args()
    if not 1 <= args.budget_seconds <= 3600:
        parser.error("Budget must be within one hour per GPU session")
    phase1, out = args.phase1.resolve(), args.output.resolve()
    parent = read_json(phase1 / "metadata.json")
    manifest = read_json(phase1 / "dataset_manifest.json")
    config = read_json(ROOT / "config.json")
    if parent["status"] != "complete" or parent["config"] != config:
        raise ValueError("Require completed Phase 1 with matching model config")
    env0 = read_json(phase1 / "environment.json")
    if os.environ["CUDA_VISIBLE_DEVICES"] != env0["cuda_visible_devices"]:
        raise ValueError("P0/P1 pilots must run on the Phase 1 GPU")
    pilot_cases = manifest["calibration"][:8]
    methods = candidates()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metadata.json").is_file() and read_json(out / "metadata.json")["status"] == "complete":
        raise FileExistsError("This output already contains a completed experiment")
    source_paths = [Path(__file__), ROOT / "sd3_fbc.py", ROOT / "sd3_runtime.py", ROOT / "data_quality.py"]
    plan = {
        "phase1": str(phase1),
        "config": config,
        "screen_cases": pilot_cases,
        "methods": methods,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
    }
    if (out / "plan.json").is_file() and read_json(out / "plan.json") != plan:
        raise ValueError("Experiment inputs or source changed since checkpoint")
    write_json(out / "plan.json", plan)
    metadata = {"status": "running", "phase1": str(phase1), "gpu_uuid": env0["cuda_visible_devices"]}
    started = time.monotonic()
    budget = Deadline(args.budget_seconds)
    signal.setitimer(signal.ITIMER_REAL, args.budget_seconds)
    try:
        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        guard, env = claim_idle_gpu()
        for key in ("cuda_visible_devices", "git_sha", "versions", "compiler", "thread_env", "torch_cuda"):
            if env[key] != env0[key]:
                raise ValueError(f"Validation environment changed at {key}")
        write_json(out / "environment.json", env)

        def check():
            guard()
            budget.check()

        pipe = load_pipeline(config)
        scheduler_config = dict(pipe.scheduler.config)
        pipe.transformer.compile(mode=config["compile_mode"], fullgraph=config["fullgraph"])
        compiled = pipe.transformer._compiled_call_impl
        actual_options = json.loads(json.dumps(compiled.get_compiler_config()))
        if actual_options != read_json(phase1 / "compiled_options.json"):
            raise ValueError("Actual compiler options differ from Phase 1")
        write_json(out / "compiled_options.json", actual_options)
        stages = {
            "p0_screen8": [m for m in methods if m["family"] != "taylorseer"],
            "p1_taylor_screen8": [m for m in methods if m["name"] == BASE20 or m["family"] == "taylorseer"],
        }
        all_results, winners = [], []
        for name, stage_methods in stages.items():
            screen = out / name
            timings = measure(pipe, config, stage_methods, pilot_cases, screen, compiled, scheduler_config, check)
            scores = calibration_quality(screen, pilot_cases, timings, check)
            rows = [{**row, **scores[row["name"]], "screen": name} for row in timings]
            baseline = next(row for row in rows if row["name"] == BASE20)
            for row in rows:
                row["speedup_vs_compiled20"] = baseline["mean_ms"] / row["mean_ms"]
            write_csv(screen / "method_pilots.csv", rows)
            all_results.extend(rows)
            winners.extend(choose_pilots(rows))
        write_csv(out / "method_pilots.csv", all_results)
        write_json(out / "method_pilots.json", all_results)
        write_json(
            out / "screen_selection.json",
            {
                "methods": winners,
                "threshold": {
                    "minimum_speedup_vs_compiled20": 1 / 0.97,
                    "maximum_clip_drop": 0.5,
                    "maximum_hps_relative_drop": 0.03,
                },
            },
        )
        if winners:
            validation = out / "validation120"
            controls_and_winners = validation_methods(winners, phase1)
            cases = manifest["validation"]
            timings = measure(pipe, config, controls_and_winners, cases, validation, compiled, scheduler_config, check)
            del compiled, pipe
            gc.collect()
            torch.cuda.empty_cache()
            quality = score_saved_images(
                validation,
                cases,
                [r["name"] for r in timings],
                BASE28,
                ROOT / "outputs" / "preparation" / "references" / "validation",
                check,
            )
            stock28 = next(row for row in timings if row["name"] == BASE28)
            stock20 = next(row for row in timings if row["name"] == BASE20)
            results = [
                {
                    **row,
                    **quality[row["name"]],
                    "speedup_vs_compiled28": stock28["mean_ms"] / row["mean_ms"],
                    "speedup_vs_compiled20": stock20["mean_ms"] / row["mean_ms"],
                }
                for row in timings
            ]
            write_csv(out / "method_validation.csv", results)
            write_json(out / "method_validation.json", results)
        metadata["status"] = "complete"
    except GPUContentionError as error:
        metadata.update(status="interrupted", error=str(error))
        return 75
    except TimeoutError as error:
        metadata.update(status="timed_out", error=str(error))
        raise
    except Exception:
        metadata.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        metadata["gpu_session_seconds"] = time.monotonic() - started
        write_json(out / "metadata.json", metadata)


def on_timeout(_signal, _frame):
    raise TimeoutError("P0/P1 pilot GPU session budget reached")


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, on_timeout)
    raise SystemExit(main())
