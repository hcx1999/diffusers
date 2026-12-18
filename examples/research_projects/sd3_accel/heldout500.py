"""Run the frozen six-method SD3 held-out test on one exclusive H100."""

import argparse
import fcntl
import gc
import hashlib
import json
import math
import random
import signal
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from accel_search import BASE, BASE28, configure
from data_quality import file_sha256, normalized_prompt, score_saved_images
from fbc_rescue import ROOT, StaticBlocks, make_infer, spec
from p0_sd3 import prior_call
from protocol import GPUContentionError
from sd3_runtime import claim_idle_gpu, load_pipeline, summarize, write_csv, write_json

from diffusers import FlowMatchEulerDiscreteScheduler


EAGER = "eager_s28_shift3"
MAIN = "static_fbc_s20_t0.06"
FAST = "static_fbc_s20_t0.08"
STOCK14 = "stock_s14_shift3"
STOCK12 = "stock_s12_shift3"
REPEATS = 2
ORDER_SEED = 20261222
PREPARATION = ROOT / "outputs/preparation"


def read_json(path):
    return json.loads(path.read_text())


def frozen_plan():
    manifest_file = PREPARATION / "manifest.json"
    manifest = read_json(manifest_file)
    cases = manifest["test"]
    earlier = [case for split in ("smoke", "calibration", "validation") for case in manifest[split]]
    prompts = {normalized_prompt(case["prompt"]) for case in cases}
    ids = {case["id"] for case in cases}
    if len(cases) != 500 or len(ids) != 500 or len(prompts) != 500:
        raise ValueError("Require 500 distinct held-out MJHQ prompts")
    if any(case["id"] in ids or normalized_prompt(case["prompt"]) in prompts for case in earlier):
        raise ValueError("The held-out split overlaps the earlier splits")
    if {case["seed"] for case in cases} != {42}:
        raise ValueError("The frozen test expects image seed 42")
    references_file = PREPARATION / "references/references.json"
    references = {r["id"] for r in read_json(references_file)["records"] if r["split"] == "test"}
    if not ids <= references or any(not (PREPARATION / "references/test" / f"{key}.jpg").is_file() for key in ids):
        raise FileNotFoundError("Require all 500 exact MJHQ reference images")
    config = read_json(ROOT / "config.json")
    proposed = read_json(ROOT / "outputs/fbc_rescue_gpu4_static/validation/proposed_heldout_configs.json")
    static = [spec(MAIN, 20, 4.0, "static_fbc", 0.06), spec(FAST, 20, 4.0, "static_fbc", 0.08)]
    if proposed["methods"] != static:
        raise ValueError("Frozen FBC configurations differ from the validated settings")
    eager = {**spec(EAGER, 28, 3.0), "mode": "eager"}
    return {
        "config": {**config, "repeats": REPEATS},
        "methods": [eager, spec(BASE28, 28, 3.0), static[0], spec(STOCK14, 14, 3.0), static[1], spec(STOCK12, 12, 3.0)],
        "cases": cases,
        "order_seed": ORDER_SEED,
        "bootstrap_seed": 20261222,
        "bootstrap_samples": 3000,
        "manifest_sha256": file_sha256(manifest_file),
        "reference_manifest_sha256": file_sha256(references_file),
        "qualitative_rule": "Rank distinct categories by the best prompt's sum of HPS-gain and LPIPS-gain percentile ranks for FBC 0.06 vs stock 14. Prefer gains on both metrics. Break ties by case ID.",
    }


def freeze(out, plan):
    path = out / "frozen_configs.json"
    if path.exists():
        if read_json(path) != plan:
            raise ValueError("Cannot change a frozen test or resume a different dataset")
    else:
        write_json(path, plan)


def stage_checkpoints(out, scratch):
    """Read published checkpoints through a local view and write new ones to scratch."""
    scratch.mkdir(parents=True, exist_ok=True)
    link_paths = [out / name for name in ("frozen_configs.json", "environment.json", "attempts")]
    link_paths.extend((out / "calls").glob("*/*.json"))
    link_paths.extend((out / "images").glob("*/*.png"))
    for path in link_paths:
        target = scratch / path.relative_to(out)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(path)


def measurement_order(plan):
    rng = random.Random(plan["order_seed"])
    for case in plan["cases"]:
        for repeat in range(plan["config"]["repeats"]):
            methods = list(plan["methods"])
            rng.shuffle(methods)
            yield case, repeat, methods


def validate_call(row, case, method, repeat, position):
    steps = method["steps"]
    is_fbc = method["family"] == "static_fbc"
    hits = row["cache_hits_by_step"]
    if (
        (row["method"], row["case"], row["seed"], row["steps"]) != (method["name"], case["id"], case["seed"], steps)
        or (row["repeat"], row["position"]) != (repeat, position)
        or row["compiler_delta"]
        or not math.isfinite(row["latency_ms"])
        or row["latency_ms"] <= 0
        or row["transformer_batches"] != [2] * steps
        or row["conditional_evaluations"] != steps
        or row["unconditional_evaluations"] != steps
        or len(hits) != (steps if is_fbc else 0)
        or (hits and hits[0])
        or sum(hits) != row["cache_hits"]
        or row["executed_block_forwards"] != 24 * steps - 23 * sum(hits)
    ):
        raise ValueError(f"Invalid timed record for {method['name']} / {case['id']} / repeat {repeat}")


def generate(out, plan, guard, attempt):
    config, methods, cases = (plan[key] for key in ("config", "methods", "cases"))
    if (out / "timing_complete.json").exists():
        return
    pipe = load_pipeline(config)
    guard()
    pipe.transformer.compile(mode=config["compile_mode"], fullgraph=config["fullgraph"])
    compiled = pipe.transformer._compiled_call_impl
    compiled_options = json.loads(json.dumps(compiled.get_compiler_config()))
    if compiled_options != read_json(BASE / "compiled_options.json"):
        raise ValueError("The compiled baseline options changed since validation")
    from torch._dynamo import config as dynamo

    dynamo.fail_on_recompile_limit_hit = True
    block_graphs = StaticBlocks(pipe.transformer)
    infer = make_infer(block_graphs)
    schedulers = {
        m["name"]: FlowMatchEulerDiscreteScheduler.from_config(dict(pipe.scheduler.config), shift=m["shift"])
        for m in methods
    }
    traces = {}
    for method in methods:
        name = method["name"]
        (out / "calls" / name).mkdir(parents=True, exist_ok=True)
        (out / "images" / name).mkdir(parents=True, exist_ok=True)
        for _ in range(config["warmup"]):
            _, warm = infer(pipe, config, method, cases[0], compiled, schedulers, guard)
        if warm["compiler_delta"]:
            raise RuntimeError(f"Compiler activity persisted through warmup for {name}")
        scheduler = schedulers[name]
        traces[name] = {"last_warmup": warm, "config": dict(scheduler.config), "sigmas": scheduler.sigmas.tolist(),
                        "timesteps": scheduler.timesteps.tolist()}
        print(f"Warmed {name}", flush=True)
    write_json(attempt / "warmup.json", traces)
    write_json(attempt / "compiled_options.json", compiled_options)
    records = {m["name"]: [] for m in methods}
    for index, (case, repeat, order) in enumerate(measurement_order(plan)):
        for position, method in enumerate(order):
            name = method["name"]
            record_path = out / "calls" / name / f"{case['id']}.r{repeat}.json"
            image_path = out / "images" / name / f"{case['id']}.png"
            if record_path.exists():
                row = prior_call(record_path, image_path, method, case) if repeat == 0 else read_json(record_path)
                validate_call(row, case, method, repeat, position)
            else:
                try:
                    image, row = infer(pipe, config, method, case, compiled, schedulers, guard)
                except GPUContentionError:
                    write_json(attempt / "interrupted_measurement.json", {"method": name, "case": case["id"], "repeat": repeat})
                    raise
                row.update(repeat=repeat, position=position, attempt=attempt.name,
                           pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest())
                if row["compiler_delta"]:
                    write_json(attempt / "timed_compiler_activity.json", row)
                validate_call(row, case, method, repeat, position)
                if repeat == 0:
                    pending = image_path.with_suffix(".pending")
                    image.save(pending, format="PNG")
                    pending.replace(image_path)
                write_json(record_path, row)
            records[name].append(row)
        if repeat == REPEATS - 1:
            print(f"heldout500: {index // REPEATS + 1}/{len(cases)}", flush=True)
    rows = []
    with (out / "calls.jsonl").open("w") as stream:
        for method in methods:
            calls = records[method["name"]]
            if len(calls) != len(cases) * REPEATS:
                raise ValueError("Missing frozen timings")
            for row in calls:
                stream.write(json.dumps(row) + "\n")
            rows.append({**method, **summarize([r["latency_ms"] for r in calls]),
                         "peak_mib": max(r["peak_mib"] for r in calls),
                         "mean_cache_hits": statistics.mean(r["cache_hits"] for r in calls),
                         "mean_block_forwards": statistics.mean(r["executed_block_forwards"] for r in calls)})
    write_csv(out / "latency.csv", rows)
    write_json(out / "timing_complete.json", {"timed_calls": sum(map(len, records.values())), "images": len(methods) * len(cases)})


def run(out, plan, scratch=None):
    attempt = out / "attempts" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    attempt.mkdir(parents=True)
    state = {"status": "starting"}
    started = time.monotonic()
    try:
        configure()
        guard, env = claim_idle_gpu()
        previous_env = out / "environment.json"
        if previous_env.exists() and read_json(previous_env)["cuda_visible_devices"] != env["cuda_visible_devices"]:
            raise ValueError("Resume the frozen experiment on the original physical GPU")
        if not previous_env.exists():
            write_json(previous_env, env)
        write_json(attempt / "environment.json", env)
        state.update(status="timing", gpu_uuid=env["cuda_visible_devices"])
        write_json(out / "status.json", state)
        work = scratch or out
        if scratch is not None:
            stage_checkpoints(out, scratch)
        generate(work, plan, guard, attempt)
        gc.collect()
        torch.cuda.empty_cache()
        state["status"] = "scoring"
        write_json(out / "status.json", state)
        if not (work / "quality_metadata.json").exists():
            score_saved_images(work, plan["cases"], [m["name"] for m in plan["methods"]], BASE28,
                               PREPARATION / "references/test", guard)
        state["status"] = "scored"
        return 0
    except GPUContentionError as error:
        state.update(status="contention", error=str(error))
        return 75
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        state["elapsed_s"] = time.monotonic() - started
        write_json(attempt / "status.json", state)
        write_json(out / "status.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT / "outputs"):
        raise ValueError("Keep held-out outputs under this research directory")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = frozen_plan()
        freeze(out, plan)
        return run(out, plan, args.scratch.resolve() if args.scratch else None)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    raise SystemExit(main())
