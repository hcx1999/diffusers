"""Locked 12-prompt screening and 120-prompt evaluation for SD3 Medium."""

import argparse
import gc
import json
import os
import signal
import statistics
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from data_quality import _historical_import, score_saved_images
from diagnose import compiler_counters
from p0_sd3 import BASE28, GuidanceReuse, activate, candidate, infer, measure
from phase1_stock import Deadline, read_json
from probe_interfaces import _count_compute, _isolated_hooks
from protocol import GPUContentionError
from sd3_runtime import claim_idle_gpu, compiler_activity, generation_kwargs, load_pipeline, write_csv, write_json

from diffusers import FlowMatchEulerDiscreteScheduler


ROOT = Path(__file__).resolve().parent
BASE = Path("outputs/phase1_stock_20261202_gpu7_queued_attempt8")
CONTROLS = ("stock_s28_shift3", "stock_s20_shift4", "stock_s16_shift3", "stock_s10_shift4", "stock_s8_shift5")
SHIFT = {14: 3.0, 16: 3.0, 18: 3.0, 20: 4.0}


def group():
    for n, shift in SHIFT.items():
        for pct in (35, 50, 65):
            yield candidate(f"s{n}_tail{pct}", "cutoff", round(n * pct / 100), n, shift)
        for interval in (2, 3):
            for weight in (0.85, 1.0):
                opts = {"interval": interval, "weight": weight, "prefix": 3}
                yield candidate(f"s{n}_reuse{interval}_w{weight:g}", "guidance", opts, n, shift)
        yield candidate(f"s{n}_reuse_late", "guidance", {"interval": 3, "weight": 0.85, "prefix": n // 2}, n, shift)
        yield candidate(
            f"s{n}_reuse_tail",
            "guidance",
            {"interval": 3, "weight": 1.0, "prefix": 3, "cutoff": round(n * 0.65)},
            n,
            shift,
        )


def velocity_group():
    for n, interval in ((14, 2), (16, 2), (18, 2), (20, 2), (16, 3), (20, 3)):
        for cutoff in (None, round(n * 0.5)):
            opts = {"interval": interval, "weight": 0.85, "cutoff": cutoff}
            name = f"s{n}_vel{interval}" + (f"_tail{cutoff}" if cutoff is not None else "")
            yield candidate(name, "velocity", opts, n, SHIFT[n])


class Direction(GuidanceReuse):
    """Zero-order CFG reuse with damping and a possible terminal cutoff."""

    def __init__(self, fn, spec, steps, scale):
        super().__init__(fn, spec["interval"], spec["prefix"], steps, scale)
        self.weight = spec["weight"]
        self.cutoff = spec.get("cutoff")

    def __call__(self, **kwargs):
        if self.cutoff is not None and len(self.batches) >= self.cutoff:
            inputs = {**kwargs, **{key: kwargs[key][-1:] for key in self.batch_inputs}}
            self.direction = None
            self.batches.append(1)
            value = self.model(**inputs)[0]
            return (torch.cat((value, value)),)
        output = super().__call__(**kwargs)
        if self.batches[-1] == 1 and self.weight != 1:
            value = output[0][:1] + (self.weight - 1) * (self.scale - 1) * self.direction
            return (torch.cat((value, value)),)
        return output


class Velocity:
    """Predict from the two latest exact velocities and the actual sigma spacing."""

    def __init__(self, fn, spec, sigmas, scale):
        self.fn, self.spec, self.sigmas, self.scale = fn, spec, sigmas, scale
        self.batches, self.history = [], []
        self.last_batch = None

    def __call__(self, **kwargs):
        i = len(self.batches)
        cutoff = self.spec.get("cutoff")
        batch = 1 if cutoff is not None and i >= cutoff else 2
        if batch != self.last_batch:
            self.history.clear()
            self.last_batch = batch
        keep = i < 3 or i >= len(self.sigmas) - 2 or len(self.history) < 2
        if keep or i - self.history[-1][0] >= self.spec["interval"]:
            feed = kwargs
            if batch == 1:
                feed = {**kwargs, **{key: kwargs[key][-1:] for key in GuidanceReuse.batch_inputs}}
            raw = self.fn(**feed)[0]
            if batch == 2:
                uncond, cond = raw.chunk(2)
                raw = uncond + self.scale * (cond - uncond)
            self.history = (self.history + [(i, raw)])[-2:]
            self.batches.append(batch)
        else:
            (prev, v_prev), (last, v_last) = self.history
            ratio = (self.sigmas[i] - self.sigmas[last]) / (self.sigmas[last] - self.sigmas[prev])
            raw = v_last + self.spec["weight"] * ratio * (v_last - v_prev)
            self.batches.append(0)
        return (torch.cat((raw, raw)),)


def enter_cache(stack, model, family, value, steps):
    from sd3_fbc import sd3_first_block_cache

    from diffusers.hooks import TaylorSeerCacheConfig, apply_taylorseer_cache
    from diffusers.models.cache_utils import CacheMixin

    if family == "first_block_cache":
        stack.enter_context(sd3_first_block_cache(model, value))
    elif family == "raw_fbc":
        from diffusers.hooks import FirstBlockCacheConfig, apply_first_block_cache

        stack.enter_context(_isolated_hooks(model))
        apply_first_block_cache(model, FirstBlockCacheConfig(threshold=value))
        stack.enter_context(CacheMixin.cache_context(model, "cond"))
    else:
        stack.enter_context(_isolated_hooks(model))
        apply_taylorseer_cache(
            model,
            TaylorSeerCacheConfig(
                cache_interval=value,
                disable_cache_before_step=3,
                disable_cache_after_step=steps - 2,
                max_order=1,
                taylor_factors_dtype=torch.float16,
            ),
        )
        if family != "raw_taylor":
            stack.enter_context(CacheMixin.cache_context(model, "cond"))


@contextmanager
def screen_activation(base_activate, pipe, config, method, case, compiled, schedulers):
    family = method["family"]
    if family in ("stock", "cutoff"):
        with base_activate(pipe, config, method, case, compiled, schedulers) as active:
            yield active
        return
    model = pipe.transformer
    pipe.scheduler = schedulers[method["name"]]
    kwargs = generation_kwargs(config, case, num_inference_steps=method["steps"])
    if family == "guidance":
        wrapper = Direction(compiled, method["value"], method["steps"], config["guidance_scale"])
    elif family == "velocity":
        pipe.scheduler.set_timesteps(method["steps"], device="cpu")
        sigmas = pipe.scheduler.sigmas[: method["steps"]].tolist()
        wrapper = Velocity(compiled, method["value"], sigmas, config["guidance_scale"])
    else:
        from diffusers.callbacks import SD3CFGCutoffCallback

        value = method["value"]
        cut = value["cutoff"] if family == "cache_tail" else None
        combo = family in ("cache_tail", "cache_reuse")
        cache = value["family"] if combo else family
        parameter = value["parameter"] if combo else value
        batches = []
        with ExitStack() as cache_scope:
            if cut is not None:
                kwargs["callback_on_step_end"] = SD3CFGCutoffCallback(
                    cutoff_step_ratio=None, cutoff_step_index=cut - 1
                )

            def call_cached(**feed):
                batch = int(feed["hidden_states"].shape[0])
                if not batches or batches[-1] != batch:
                    cache_scope.close()
                    remaining = method["steps"] - len(batches)
                    enter_cache(cache_scope, model, cache, parameter, remaining)
                batches.append(batch)
                return compiled(**feed)

            forward = call_cached
            if family == "cache_reuse":
                forward = Direction(call_cached, value["guidance"], method["steps"], config["guidance_scale"])
            with patch.object(model, "_compiled_call_impl", forward):
                yield kwargs, batches
        return
    with patch.object(model, "_compiled_call_impl", wrapper):
        yield kwargs, wrapper.batches


def infer_search(pipe, config, method, case, compiled, schedulers, check, count=False):
    if method["family"] in ("stock", "cutoff", "guidance"):
        return infer(pipe, config, method, case, compiled, schedulers, check, count=count)
    check()
    observed = {}
    with screen_activation(activate, pipe, config, method, case, compiled, schedulers) as (kwargs, batches):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = compiler_counters()
        start = time.perf_counter()
        img = pipe(**kwargs).images[0]
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        peak = torch.cuda.max_memory_allocated() / 2**20
        activity = compiler_activity(before, compiler_counters())
    check()
    if len(batches) != method["steps"] or any(b not in (0, 1, 2) for b in batches):
        raise RuntimeError(f"Invalid observed transformer batches {batches}")
    if method["family"] == "velocity" and 0 not in batches:
        raise RuntimeError("Velocity candidate did not skip any full Transformer forwards")
    if method["family"] in ("cache_tail", "cache_reuse") and 1 not in batches:
        raise RuntimeError("Cache + cutoff candidate did not switch to conditional BS1")
    return img, {
        "method": method["name"],
        "case": case["id"],
        "seed": case["seed"],
        "steps": method["steps"],
        "latency_ms": elapsed,
        "peak_mib": peak,
        "transformer_batches": batches,
        "conditional_evaluations": sum(b > 0 for b in batches),
        "unconditional_evaluations": batches.count(2),
        "compiler_delta": activity,
        "predicted_steps": batches.count(0),
        "compute_counts": observed,
    }


def run_probe(mode, out, pipe, config, smoke, compiled, scheduler, check):
    import traceback

    names = {
        "cutoff": [candidate("official_cutoff", "cutoff", 10)],
        "first_block_cache": [
            candidate("official_fbc", "raw_fbc", 0.05),
            candidate("adapted_fbc", "first_block_cache", 0.06),
        ],
        "taylorseer": [candidate("official_taylor", "raw_taylor", 3), candidate("adapted_taylor", "taylorseer", 3)],
    }
    cases = smoke[:2]
    stock20 = candidate("compiled_stock20")
    stock28 = candidate(BASE28, steps=28, shift=3.0)
    all_methods = [stock28, stock20, *names[mode]]
    schedulers = {
        m["name"]: FlowMatchEulerDiscreteScheduler.from_config(scheduler, shift=m["shift"]) for m in all_methods
    }
    rows = []
    for m in all_methods:
        data = {**m, "status": "started", "timed": []}
        rows.append(data)
        try:
            for i in range(config["warmup"]):
                _, record = infer_search_for_probe(pipe, config, m, cases[i % 2], compiled, schedulers, check)
                print(m["name"], "warmup", i + 1, record["compiler_delta"], flush=True)
            for case in cases:
                image, record = infer_search_for_probe(pipe, config, m, case, compiled, schedulers, check)
                image.save(out / f"{m['name']}_{case['id']}.png")
                data["timed"].append(record)
            data["mean_ms"] = statistics.mean(r["latency_ms"] for r in data["timed"])
            data["compile_free"] = not any(r["compiler_delta"] for r in data["timed"])
            data["status"] = "complete" if data["compile_free"] else "recompiled"
            if m["family"] in ("first_block_cache", "taylorseer"):
                # Eager counting hooks avoid changing the compiled timing graph.
                with _count_compute(pipe.transformer) as counts:
                    infer_search_for_probe(pipe, config, m, cases[0], pipe.transformer._call_impl, schedulers, check)
                data["untimed_eager_compute_counts"] = dict(counts)
                data["fewer_projections_eager"] = sum(
                    n for key, n in counts.items() if key.startswith("actual_attention_q.")
                ) < m["steps"] * len(pipe.transformer.transformer_blocks)
        except (GPUContentionError, TimeoutError) as error:
            data.update(status="interrupted", error=str(error))
            raise
        except Exception as error:
            if m["family"] == "stock":
                raise
            data.update(
                status="incompatible",
                error=f"{type(error).__name__}: {error}",
                traceback=traceback.format_exc(limit=5),
            )
            print(m["name"], data["status"], str(error)[:190], flush=True)
        finally:
            write_json(out / "result.json", rows)
    return rows


def infer_search_for_probe(*args):
    with patch("p0_sd3.activate", lambda *a: screen_activation(activate, *a)):
        return infer_search(*args)


def build_screen(root):
    methods = list(group())
    kept = []
    decisions = root / "cache_decisions.json"
    excluded = read_json(decisions) if decisions.is_file() else {}
    for names, family, parameters in (
        ("first_block_cache", "first_block_cache", (0.035, 0.06, 0.08)),
        ("taylorseer", "taylorseer", (2, 3, 4)),
    ):
        if excluded.get(family, {}).get("decision") == "exclude":
            continue
        pointer = root / f"{names}_result_path.txt"
        experiment = Path(pointer.read_text().strip()) if pointer.is_file() else root / names
        path = experiment / "result.json"
        rows = read_json(path) if path.is_file() else []
        stock = next((row for row in rows if row["name"] == "compiled_stock20"), None)
        eligible = [
            r
            for r in rows
            if r["family"] == family
            and r["status"] == "complete"
            and r.get("fewer_projections_eager")
            and stock
            and r["mean_ms"] < stock["mean_ms"] * 0.97
        ]
        if not eligible:
            continue
        kept.append(family)
        methods.extend(candidate(f"s20_{family}_{v:g}", family, v) for v in parameters)
        for n in (14, 16, 18):
            for pct in (0.35, 0.50, 0.65):
                cut = round(n * pct)
                methods.append(
                    candidate(
                        f"s{n}_{family}_tail{cut}",
                        "cache_tail",
                        {"family": family, "parameter": eligible[0]["value"], "cutoff": cut},
                        n,
                        SHIFT[n],
                    )
                )
        for n in (14, 16):
            methods.append(
                candidate(
                    f"s{n}_{family}_reuse_tail",
                    "cache_reuse",
                    {
                        "family": family,
                        "parameter": eligible[0]["value"],
                        "guidance": {"interval": 3, "weight": 0.85, "prefix": 3, "cutoff": round(n * 0.65)},
                    },
                    n,
                    SHIFT[n],
                )
            )
    if not kept:
        methods.extend(velocity_group())
    return methods


def quality_screen(stage, cases, rows, check):
    """Score in small chunks so screening breadth does not increase HPS memory."""
    from PIL import Image

    scorer = _historical_import("fp16_metrics").FewStepMetrics()
    names = [row["name"] for row in rows]
    results = {name: [] for name in names}
    with (stage / "quality.jsonl").open("w") as log:
        for case in cases:
            text = scorer.text_features([case["prompt"]])
            with Image.open(stage / "images" / BASE28 / f"{case['id']}.png") as saved:
                reference = saved.convert("RGB")
            for start in range(0, len(names), 6):
                check()
                methods = names[start : start + 6]
                images = []
                for method in methods:
                    with Image.open(stage / "images" / method / f"{case['id']}.png") as saved:
                        images.append(saved.convert("RGB"))
                metrics = scorer.score(images, text.expand(len(images), -1))
                for name, im, metric in zip(methods, images, metrics, strict=True):
                    value = {
                        "method": name,
                        "case": case["id"],
                        "clipscore": metric["clipscore"],
                        "hpsv2_1": metric["hpsv2_1"],
                        "lpips_vs_reference": 0.0 if name == BASE28 else scorer.lpips(reference, im),
                    }
                    results[name].append(value)
                    log.write(json.dumps(value, allow_nan=False) + "\n")
    for row in rows:
        observations = results[row["name"]]
        for metric in ("clipscore", "hpsv2_1", "lpips_vs_reference"):
            row[metric] = statistics.mean(item[metric] for item in observations)
    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def select(rows, baseline_ms):
    fast_reference = next(row for row in rows if row["name"] == "stock_s8_shift5")
    candidates = [
        r
        for r in rows
        if r["family"] != "stock"
        and 1.8 <= baseline_ms / r["mean_ms"] <= 2.8
        and r["hpsv2_1"] >= fast_reference["hpsv2_1"] * 0.95
        and r["clipscore"] >= fast_reference["clipscore"] - 0.5
        and r["lpips_vs_reference"] <= fast_reference["lpips_vs_reference"] + 0.04
    ]
    directions = {"mean_ms": -1, "hpsv2_1": 1, "clipscore": 1, "lpips_vs_reference": -1}

    def dominates(a, b):
        delta = [(a[k] - b[k]) * sign for k, sign in directions.items()]
        return min(delta) >= 0 and max(delta) > 0

    frontier = [r for r in candidates if not any(dominates(other, r) for other in candidates)]
    order = []
    for lo, hi in ((495, 580), (580, 620), (620, 655), (655, 700), (700, 710), (710, 780)):
        tier = [r for r in frontier if lo <= r["mean_ms"] < hi]
        if tier:
            order.append(max(tier, key=lambda r: (r["hpsv2_1"], r["clipscore"], -r["lpips_vs_reference"])))
    if len(order) < 4:
        remainder = sorted((r for r in frontier if r not in order), key=lambda r: -r["hpsv2_1"])
        order.extend(remainder[: 4 - len(order)])
    return [{k: r[k] for k in candidate("template")} for r in order]


def observations(path, metric):
    import csv

    with path.open() as handle:
        return {(row["method"], row["case"]): float(row[metric]) for row in csv.DictReader(handle)}


def paired_results(out, rows, baseline):
    quality = out / "validation120" / "quality.csv"
    controls = [r for r in rows if r["family"] == "stock"]
    data = {m: observations(quality, m) for m in ("hpsv2_1", "clipscore")}
    cases = sorted({key[1] for key in data["hpsv2_1"]})
    rng = np.random.default_rng(20261204)
    indexes = rng.integers(0, len(cases), size=(3000, len(cases)))
    result = []
    for row in rows:
        row["speedup_vs_1388ms"] = baseline / row["mean_ms"]
        if row["family"] == "stock":
            continue
        # Require the control to be at least as fast and prefer the closest tested control.
        matched = min(
            (r for r in controls if r["mean_ms"] <= row["mean_ms"] * 1.02),
            key=lambda r: abs(row["mean_ms"] - r["mean_ms"]),
            default=None,
        )
        if matched is None:
            continue
        record = {
            "candidate": row["name"],
            "control": matched["name"],
            "latency_gap_ms": row["mean_ms"] - matched["mean_ms"],
            "fid_delta": row["fid_subset"] - matched["fid_subset"],
        }
        for metric, values in data.items():
            diffs = np.array([values[row["name"], c] - values[matched["name"], c] for c in cases])
            record[metric] = {
                "delta": float(diffs.mean()),
                "paired_ci95": np.percentile(diffs[indexes].mean(axis=1), [2.5, 97.5]).tolist(),
            }
        record["same_latency_window"] = abs(record["latency_gap_ms"]) <= 55
        record["clear_win"] = (
            record["same_latency_window"]
            and record["hpsv2_1"]["paired_ci95"][0] > 0
            and record["clipscore"]["paired_ci95"][0] > -0.3
        )
        result.append(record)
    write_json(out / "matched_controls.json", result)
    return result


def config_and_data():
    config = read_json(ROOT / "config.json")
    manifest = read_json(ROOT / "outputs" / "preparation" / "manifest.json")
    return config, manifest["smoke"], manifest["validation"]


def configure():
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def on_timeout(*_):
    raise TimeoutError("GPU phase budget reached")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--phase", choices=("probe", "screen"), required=True)
    parser.add_argument("--method", choices=("cutoff", "first_block_cache", "taylorseer"))
    parser.add_argument("--probe-root", type=Path)
    parser.add_argument("--smoke-from", type=Path)
    parser.add_argument("--budget-seconds", type=int, default=3600)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    config, smoke, validation = config_and_data()
    old_rows = read_json(BASE / "stock_controls.json")
    old_table = {r["name"]: r for r in old_rows}
    baseline = old_table[CONTROLS[0]]["mean_ms"]
    start = time.monotonic()
    meta = {
        "status": "running",
        "phase": args.phase,
        "method": args.method,
        "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "baseline_ms": baseline,
    }
    budget = Deadline(args.budget_seconds)
    signal.setitimer(signal.ITIMER_REAL, args.budget_seconds)
    configure()
    try:
        guard, env = claim_idle_gpu()
        write_json(out / "environment.json", env)
        stage_spec = {
            "phase": args.phase,
            "method": args.method,
            "gpu_uuid": env["cuda_visible_devices"],
            "config": config,
            "case_ids": [r["id"] for r in smoke],
            "validation_ids": [r["id"] for r in validation] if args.phase == "screen" else [],
        }
        spec_path = out / "stage_inputs.json"
        if spec_path.is_file() and read_json(spec_path) != stage_spec:
            raise ValueError("Run inputs changed since the previous attempt")
        write_json(spec_path, stage_spec)

        def check():
            guard()
            budget.check()

        pipe = load_pipeline(config)
        pipe.transformer.compile(mode=config["compile_mode"], fullgraph=config["fullgraph"])
        compiled = pipe.transformer._compiled_call_impl
        opts = json.loads(json.dumps(compiled.get_compiler_config()))
        if opts != read_json(BASE / "compiled_options.json"):
            raise ValueError("Compiled options differ from the 28-step reference")
        write_json(out / "compiled_options.json", opts)
        scheduler = dict(pipe.scheduler.config)
        if args.phase == "probe":
            rows = run_probe(args.method, out, pipe, config, smoke, compiled, scheduler, check)
            write_json(out / "result.json", rows)
            write_csv(
                out / "probe_summary.csv",
                [
                    {
                        **{k: row.get(k) for k in ("name", "family", "status", "mean_ms", "compile_free", "error")},
                        "timed_compiler_deltas": json.dumps([r["compiler_delta"] for r in row["timed"]]),
                        "observed_batches": json.dumps([r["transformer_batches"] for r in row["timed"]]),
                        "speedup_vs_1388ms": baseline / row["mean_ms"] if row.get("mean_ms") else None,
                    }
                    for row in rows
                ],
            )
        else:
            from torch._dynamo import config as dynamo_config

            dynamo_config.fail_on_recompile_limit_hit = True
            write_csv(out / "phase1_all_controls.csv", old_rows)
            methods = build_screen(args.probe_root)
            control_methods = [
                candidate(name, steps=old_table[name]["steps"], shift=old_table[name]["shift"])
                for name in CONTROLS[1:]
            ]
            stock = candidate(BASE28, steps=28, shift=3.0)
            with (
                patch("p0_sd3.activate", lambda *a: screen_activation(activate, *a)),
                patch("p0_sd3.infer", infer_search),
            ):
                if args.smoke_from:
                    import csv
                    import hashlib
                    import shutil

                    previous = args.smoke_from.resolve()
                    saved = read_json(previous / "stage_inputs.json")
                    saved_env = read_json(previous / "environment.json")
                    comparable = ("gpu", "capability", "versions", "git_sha", "torch_cuda", "compiler", "thread_env")
                    if (
                        {k: v for k, v in saved.items() if k != "gpu_uuid"}
                        != {k: v for k, v in stage_spec.items() if k != "gpu_uuid"}
                        or any(env.get(k) != saved_env.get(k) for k in comparable)
                        or read_json(previous / "compiled_options.json") != opts
                    ):
                        raise ValueError("Saved smoke does not match this GPU model, checkpoint, compiler and cases")
                    from_file = previous / "smoke_summary.csv"
                    with from_file.open() as handle:
                        rows = list(csv.DictReader(handle))
                    measured = {m["name"]: m for m in read_json(previous / "smoke12/stage_spec.json")["methods"]}
                    for row in rows:
                        row.update(measured[row["name"]])
                        for key in ("mean_ms", "clipscore", "hpsv2_1", "lpips_vs_reference"):
                            row[key] = float(row[key])
                    if len(rows) != len(methods) + 5 or any(int(r["count"]) != len(smoke) for r in rows):
                        raise ValueError("Incomplete smoke table")
                    shutil.copy2(from_file, out / "smoke_summary.csv")
                    write_json(
                        out / "smoke_provenance.json",
                        {
                            "source": str(previous),
                            "gpu_uuid": saved["gpu_uuid"],
                            "sha256": hashlib.sha256(from_file.read_bytes()).hexdigest(),
                        },
                    )
                else:
                    stage = out / "smoke12"
                    rows = measure(
                        pipe, config, [stock, *control_methods, *methods], smoke, stage, compiled, scheduler, check
                    )
                    rows = quality_screen(stage, smoke, rows, check)
                    for row in rows:
                        row["speedup_vs_1388ms"] = baseline / row["mean_ms"]
                    write_csv(out / "smoke_summary.csv", rows)
                picked = select(rows, baseline)
                write_json(
                    out / "validation_selection.json",
                    {
                        "methods": picked,
                        "source": "12 smoke prompts",
                        "quality_floor": "HPS at least 95% of stock 8-step shift 5, CLIP within 0.5 points, LPIPS within 0.04",
                    },
                )
                if picked:
                    stage = out / "validation120"
                    # Add 12- and 14-step controls to resolve neighboring latency points.
                    neighbors = [
                        candidate(n, steps=old_table[n]["steps"], shift=old_table[n]["shift"])
                        for n in ("stock_s12_shift3", "stock_s14_shift3")
                    ]
                    timings = measure(
                        pipe,
                        config,
                        [stock, *control_methods, *neighbors, *picked],
                        validation,
                        stage,
                        compiled,
                        scheduler,
                        check,
                        reject_unsteady=True,
                    )
                    del pipe, compiled
                    gc.collect()
                    torch.cuda.empty_cache()
                    quality = score_saved_images(
                        stage,
                        validation,
                        [r["name"] for r in timings],
                        BASE28,
                        ROOT / "outputs/preparation/references/validation",
                        check,
                    )
                    results = [{**row, **quality[row["name"]]} for row in timings]
                    paired_results(out, results, baseline)
                    write_csv(out / "validation_summary.csv", sorted(results, key=lambda r: r["mean_ms"]))
                    from accel_search_report import render

                    render(out)
        meta["status"] = "complete"
    except GPUContentionError as error:
        meta.update(status="interrupted", error=str(error))
        return 75
    except TimeoutError as error:
        meta.update(status="timed_out", error=str(error))
        return 124
    except BaseException as error:
        meta.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        meta["gpu_session_seconds"] = time.monotonic() - start
        write_json(out / "metadata.json", meta)
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, on_timeout)
    raise SystemExit(main())
