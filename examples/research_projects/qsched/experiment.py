"""Q-Sched calibration, validation and final paired benchmarks on a single H100."""

import argparse
import csv
import gc
import hashlib
import json
import random
import shutil
import time
import traceback
from collections import defaultdict
from pathlib import Path

import torch
from backend import environment
from data import splits
from diagnose import compiler_counters
from distribution import score_stage
from evaluate import stats
from metrics import ImageMetrics, panel
from PIL import Image
from protocol import digest, write_json
from quality_metrics import CLIP_ID, CLIP_REVISION
from report import render
from runtime import guard, image_call, load_pipeline, native_int8_evidence, selected_device
from schedule import Schedule
from search import Search


BASE = "fp16_4"
GRID = "qsched_4_grid"
ORIGINAL = "qsched_4"


def csv_file(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_summary(out, results):
    write_json(out / "summary.json", results)
    csv_file(out / "summary.csv", [dict(method=k, **v) for k, v in results.items()])


def measure_memory(config, programs, compiled, case, out, deadline):
    out.mkdir()
    measurements = {}
    for precision in {p for p, _ in programs.values()}:
        deadline()
        pipe = load_pipeline(config, precision, compiled, out)
        for name, (p, program) in programs.items():
            if p != precision:
                continue
            image_call(pipe, config, [case], program)
            torch.cuda.synchronize()
            guard()
            torch.cuda.reset_peak_memory_stats()
            image_call(pipe, config, [case], program)
            torch.cuda.synchronize()
            measurements[name] = torch.cuda.max_memory_allocated() / 2**20
            guard()
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    write_json(out / "peak_standalone_mib.json", measurements)
    return measurements


def resume_metadata(previous, state, parts):
    prior = json.loads((previous / "metadata.json").read_text())
    for key in ("config", "clip"):
        if prior[key] != state[key]:
            raise ValueError(f"Resume {key} differs from the recorded configuration")
    for key in ("gpu", "capability", "torch_cuda", "compiler", "thread_env", "versions", "git_sha"):
        if prior["environment"][key] != state["environment"][key]:
            raise ValueError(f"Resume environment differs at {key}")
    if json.loads((previous / "splits.json").read_text()) != parts:
        raise ValueError("Resume data split differs")
    for name in ("runtime.py", "schedule.py", "metrics.py"):
        if digest(previous / "source" / name) != digest(Path(name)):
            raise ValueError(f"Resume experiment implementation differs at {name}")
    backend = prior["selected_backend"]
    history = json.loads((previous / "backend_selection.json").read_text())
    smoke_path = Path(prior.get("smoke_source", previous / "smoke"))
    if not history[backend].get("verified") or not (smoke_path / "summary.json").is_file():
        raise ValueError("Resume requires a verified backend and completed smoke")
    return prior, {backend: history[backend]}


def is_efficient(results, method):
    x = results[method]
    return not any(
        y["mean_s"] <= x["mean_s"] and y["jaq"] >= x["jaq"] and (y["mean_s"] < x["mean_s"] or y["jaq"] > x["jaq"])
        for key, y in results.items()
        if key != method
    )


def replay_calls(source, out, cases, names, repeats):
    """Reuse only complete paired prompts with intact checkpoint images."""
    logged = defaultdict(list)
    for line in (source / "calls.jsonl").open():
        if not line.endswith("\n"):
            break
        row = json.loads(line)
        logged[row["case"]].append(row)
    expected = {(name, repeat) for name in names for repeat in range(repeats)}
    result = {}
    for case in cases:
        rows = logged[case["id"]]
        if len(rows) != len(expected) or {(r["method"], r["repeat"]) for r in rows} != expected:
            break
        if any(r["seed"] != case["seed"] or r["prompt"] != case["prompt"] for r in rows):
            raise ValueError("Checkpoint prompt or seed differs from current case")
        saved = {name: source / "images" / name / f"{case['id']}.png" for name in names}
        if any(not path.is_file() for path in saved.values()):
            break
        hashes = {r["method"]: r["pixel_sha256"] for r in rows if r["repeat"] == 0}
        for name, path in saved.items():
            with Image.open(path) as image:
                if hashlib.sha256(image.tobytes()).hexdigest() != hashes[name]:
                    raise ValueError(f"Checkpoint image checksum differs at {path}")
            destination = out / "images" / name
            destination.mkdir(exist_ok=True)
            shutil.copy2(path, destination / path.name)
        result[case["id"]] = rows
    print(f"Reusing {len(result)} complete checkpointed prompts", flush=True)
    return result


def measure_stage(
    stage,
    programs,
    pipes,
    config,
    cases,
    warm,
    metrics,
    out,
    deadline,
    collect_quality=True,
    generate=image_call,
    checkpoint_images=False,
    replay=None,
    gpu_guard=guard,
):
    out.mkdir()
    (out / "images").mkdir()
    names = list(programs)
    records = defaultdict(list)
    evaluations = {}
    for name, (precision, program) in programs.items():
        for _ in range(3):
            gpu_guard()
            generate(pipes[precision], config, [warm], program)
        observed = []

        def after_step(_, step_index, timestep, callback_kwargs):
            observed.append((step_index, int(timestep)))
            return callback_kwargs

        generate(pipes[precision], config, [warm], program, callback=after_step)
        if len(observed) != len(program.sample):
            raise RuntimeError(f"Unexpected denoiser evaluation count for {name}")
        evaluations[name] = observed
        torch.cuda.synchronize()
    write_json(out / "observed_denoiser_steps.json", evaluations)
    gc.collect()
    rng = random.Random(config["split_seed"])
    base_order = names.copy()
    rng.shuffle(base_order)
    retained = []
    prior_rows = replay_calls(replay, out, cases, names, config["latency_repeats"]) if replay else {}
    with (out / "calls.jsonl").open("w") as f:
        for i, case in enumerate(cases):
            deadline()
            if case["id"] in prior_rows:
                for row in prior_rows[case["id"]]:
                    f.write(json.dumps(row) + "\n")
                    records[row["method"]].append(row)
                f.flush()
                continue
            images = {}
            for repeat in range(config["latency_repeats"]):
                offset = (i + repeat) % len(names)
                order = base_order[offset:] + base_order[:offset]
                if (i // len(names) + repeat) % 2:
                    order.reverse()
                for position, name in enumerate(order):
                    precision, program = programs[name]
                    gpu_guard()
                    torch.cuda.synchronize()
                    compiled_before = compiler_counters()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    image = generate(pipes[precision], config, [case], program)[0]
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - start
                    # Sample immediately after sync, before metric or I/O allocations.
                    peak = torch.cuda.max_memory_allocated()
                    compiled_after = compiler_counters()
                    gpu_guard()
                    row = {
                        "case": case["id"],
                        "prompt": case["prompt"],
                        "seed": case["seed"],
                        "method": name,
                        "precision": precision,
                        "repeat": repeat,
                        "position": position,
                        "steps": len(program.sample),
                        "latency_s": seconds,
                        "peak_combined_mib": peak / 2**20,
                        "timed_compiler_counter_change": compiled_after != compiled_before,
                        "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                    }
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    records[name].append(row)
                    if repeat == 0:
                        images[name] = image
            if checkpoint_images:
                for name, image in images.items():
                    destination = out / "images" / name
                    destination.mkdir(exist_ok=True)
                    pending = destination / f"{case['id']}.pending"
                    image.save(pending, format="PNG")
                    pending.replace(pending.with_suffix(".png"))
            elif collect_quality:
                retained.append(images)
            print(f"{stage} timing {i + 1}/{len(cases)} {case['id']}", flush=True)
    return finalize_stage(
        programs,
        cases,
        metrics,
        out,
        deadline,
        records,
        evaluations,
        collect_quality=collect_quality,
        retained=None if checkpoint_images else retained,
        gpu_guard=gpu_guard,
    )


def finalize_stage(
    programs, cases, metrics, out, deadline, records, evaluations, collect_quality=True, retained=None, gpu_guard=guard
):
    names = list(programs)
    quality = []
    if collect_quality:
        text = metrics.text_features([case["prompt"] for case in cases])
        for i, case in enumerate(cases):
            deadline()
            gpu_guard()
            if retained is None:
                images = {}
                for name in names:
                    with Image.open(out / "images" / name / f"{case['id']}.png") as saved:
                        images[name] = saved.copy()
            else:
                images = retained[i]
            scored = metrics.score(list(images.values()), text[i : i + 1].expand(len(images), -1))
            for (name, image), score in zip(images.items(), scored):
                rel = Path("images") / name / f"{case['id']}.png"
                if retained is not None:
                    (out / rel).parent.mkdir(exist_ok=True)
                    image.save(out / rel)
                quality.append(
                    {
                        "case": case["id"],
                        "method": name,
                        "seed": case["seed"],
                        **score,
                        "lpips_vs_fp16_4": 0.0 if name == BASE else metrics.lpips(images[BASE], image),
                        "image": str(rel),
                    }
                )
            if i < 20:
                (out / "comparisons").mkdir(exist_ok=True)
                panel(list(images.items()), out / "comparisons" / f"{case['id']}.png")
            gpu_guard()
        csv_file(out / "quality.csv", quality)
    baseline = stats([r["latency_s"] for r in records[BASE]])
    results = {}
    for name, (precision, program) in programs.items():
        rows = records[name]
        v = stats([r["latency_s"] for r in rows])
        subset = [r for r in quality if r["method"] == name]
        results[name] = {
            "precision": precision,
            "steps": len(evaluations[name]),
            "calls": len(rows),
            "mean_s": v["mean"],
            "median_s": v["median"],
            "p95_s": v["p95"],
            "max_s": v["max"],
            "over_5s": sum(r["latency_s"] > 5 for r in rows),
            "over_3x_median": sum(r["latency_s"] > 3 * v["median"] for r in rows),
            "speedup": baseline["mean"] / v["mean"],
            "images_per_s": 1 / v["mean"],
            "timed_compile_changes": sum(r["timed_compiler_counter_change"] for r in rows),
            "peak_combined_mib": max(r["peak_combined_mib"] for r in rows),
            **{
                k: stats([r[k] for r in subset])["mean"] if subset else None
                for k in ("clipscore", "clip_iqa", "jaq", "lpips_vs_fp16_4")
            },
        }
        if subset and "hpsv2_1" in subset[0]:
            results[name]["hpsv2_1"] = stats([r["hpsv2_1"] for r in subset])["mean"]
    save_summary(out, results)
    return results


def run(args, config, out):
    gpu = selected_device()
    start = time.monotonic()
    history = {}
    prior_seconds = 0.0
    state = {
        "status": "running",
        "gpu_uuid": gpu,
        "config": config,
        "environment": environment(),
        "clip": [CLIP_ID, CLIP_REVISION],
        "paper": "https://proceedings.mlr.press/v306/frumkin26a.html",
        "upstream_code_revision": "1bff558a7332430848331b854af78003018c4e33",
    }
    write_json(out / "metadata.json", state)

    def deadline():
        if (time.monotonic() - start + prior_seconds) / 3600 >= config["gpu_budget_hours"]:
            raise TimeoutError("GPU time ceiling reached")

    try:
        parts = splits(config)
        write_json(out / "splits.json", parts)
        if args.resume_search_from is not None:
            previous = args.resume_search_from.resolve()
            prior, history = resume_metadata(previous, state, parts)
            prior_seconds = prior["gpu_session_seconds"] + prior.get("prior_gpu_session_seconds", 0.0)
            state["continued_from"] = str(previous)
            state["prior_gpu_session_seconds"] = prior_seconds
            state["search_source_sha256"] = digest(previous / "search.jsonl")
            write_json(out / "metadata.json", state)
            write_json(out / "backend_selection.json", history)
        warm = parts["calibration"][0]
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.set_grad_enabled(False)
        for precision, compiled in (
            ("w8a8_transformer_blocks", True),
            ("w8a8", False),
            ("w8a8", True),
            ("w4a8", False),
            ("w4a8", True),
        ):
            deadline()
            if args.resume_search_from is not None:
                continue
            if args.backend != "auto" and args.backend != f"{precision}_{'compile' if compiled else 'eager'}":
                continue
            path = out / f"{precision}_{'compile' if compiled else 'eager'}"
            path.mkdir()
            pipes = {}
            try:
                pipes["fp16"] = load_pipeline(config, "fp16", compiled, path)
                guard()
                pipes[precision] = load_pipeline(config, precision, compiled, path)
                guard()
                if compiled and digest(path / "fp16_inductor.json") != digest(path / f"{precision}_inductor.json"):
                    raise RuntimeError("A/B compiler configurations differ")
                program = Schedule.ones(4)
                for pipe in pipes.values():
                    image_call(pipe, config, [warm], program)
                del pipe
                torch.cuda.synchronize()
                preflight = measure_stage(
                    "preflight",
                    {
                        BASE: ("fp16", program),
                        "quant_4": (precision, program),
                        "quant_2": (precision, Schedule.ones(2)),
                    },
                    pipes,
                    config,
                    parts["smoke"],
                    warm,
                    None,
                    path / "latency",
                    deadline,
                    collect_quality=False,
                )
                proof = native_int8_evidence(pipes[precision], config, warm, program, path)
                guard()
                speedup = preflight["quant_4"]["speedup"]
                history[path.name] = {
                    "speedup": speedup,
                    "two_step_speedup_vs_fp16_4": preflight["quant_2"]["speedup"],
                    "verified": proof["verified"],
                    "timed_compile_changes": sum(r["timed_compile_changes"] for r in preflight.values()),
                }
                write_json(out / "backend_selection.json", history)
                if speedup > 1.0 and not history[path.name]["timed_compile_changes"]:
                    break
            except Exception as error:
                from protocol import GPUContentionError

                if isinstance(error, (GPUContentionError, TimeoutError)):
                    raise
                history[path.name] = {"error": str(error), "traceback": traceback.format_exc()}
                write_json(out / "backend_selection.json", history)
                print(f"Backend failed: {path.name}: {error}", flush=True)
            pipes.clear()
            gc.collect()
            torch.cuda.empty_cache()
        else:
            qualified = [
                (v["two_step_speedup_vs_fp16_4"], name)
                for name, v in history.items()
                if v.get("verified") and not v["timed_compile_changes"] and v["two_step_speedup_vs_fp16_4"] > 1
            ]
            if not qualified:
                state["status"] = "no_verified_end_to_end_speedup"
                return
            _, name = max(qualified)
            precision, mode = name.rsplit("_", 1)
            compiled = mode == "compile"
            path = out / name
            if args.resume_search_from is not None:
                path.mkdir()
            pipes = {p: load_pipeline(config, p, compiled, path) for p in ("fp16", precision)}
            state["speedup_source"] = "two-step preflight versus four-step FP16; no verified same-step gain"

        state["selected_backend"] = path.name
        if args.resume_search_from is not None:
            for p in pipes:
                if compiled and digest(path / f"{p}_inductor.json") != digest(
                    previous / path.name / f"{p}_inductor.json"
                ):
                    raise ValueError(f"Resume compiler configuration differs for {p}")
            probe_path = Path(prior.get("preflight_source", previous / path.name))
            state["preflight_source"] = str(probe_path)
        else:
            probe_path = path
        probe = json.loads((probe_path / "latency" / "summary.json").read_text())
        grid_trials = 3 * config["coarse_grid"] ** 2
        refinement_trials = 9 * config["refinement_trials"]
        calibration_images = (grid_trials + refinement_trials) * config["calibration_count"]
        validation_calls = 13 * config["validation_count"] * config["latency_repeats"]
        write_json(
            out / "budget_estimate.json",
            {
                "gpu_budget_hours": config["gpu_budget_hours"],
                "grid_trials": grid_trials,
                "refinement_trials": refinement_trials,
                "calibration_images": calibration_images,
                "validation_generation_calls": validation_calls,
                "test_max_generation_calls_before_selection": 13 * config["test_count"] * config["latency_repeats"],
                "batch1_four_step_quantized_mean_s": probe["quant_4"]["mean_s"],
                "calibration_generation_only_batch1_equivalent_hours": calibration_images
                * probe["quant_4"]["mean_s"]
                / 3600,
                "scope": "Batch-1 generation estimate. The search uses batching and includes quality scoring. Actual wall time is measured separately.",
            },
        )
        write_json(out / "metadata.json", state)
        metrics = ImageMetrics()
        replay = previous / "search.jsonl" if args.resume_search_from is not None else None
        search = Search(pipes[precision], config, parts["calibration"], metrics, out, deadline, replay=replay)
        grid = search.grid(4)
        programs = {
            BASE: ("fp16", Schedule.ones(4)),
            "quant_4": (precision, Schedule.ones(4)),
            GRID: (precision, grid),
        }
        write_json(out / "parameters.json", {k: v.to_dict() for k, (_, v) in programs.items()})
        if args.resume_search_from is None:
            measure_stage("smoke", programs, pipes, config, parts["smoke"], warm, metrics, out / "smoke", deadline)
        else:
            state["smoke_source"] = str(prior.get("smoke_source", previous / "smoke"))
        if args.smoke_only:
            state["status"] = "smoke_complete"
            return

        programs.pop(GRID)
        original = search.refine(ORIGINAL, grid, "endpoints")
        independent = search.refine("method1_4", grid, "independent")
        continued = search.refine("coeff_only_4", independent, "independent")
        times = search.refine("time_only_4", independent, "times")
        joint = search.refine("method2_4", independent, "joint")
        programs.update(
            {
                k: (precision, p)
                for k, p in {
                    ORIGINAL: original,
                    "method1_4": independent,
                    "time_only_4": times,
                    "coeff_only_4": continued,
                    "method2_4": joint,
                }.items()
            }
        )
        for steps in (3, 2):
            seed = search.grid(steps)
            programs[f"quant_{steps}"] = (precision, Schedule.ones(steps))
            programs[f"qsched_{steps}"] = (precision, search.refine(f"qsched_{steps}", seed, "endpoints"))
            programs[f"joint_{steps}"] = (precision, search.refine(f"joint_{steps}", seed, "joint"))
        if replay is not None:
            if search.reused != len(search.replay):
                raise ValueError("Not all recorded trials matched the replay")
            state["reused_trials"] = search.reused
            write_json(out / "metadata.json", state)
        write_json(out / "parameters.json", {k: v.to_dict() for k, (_, v) in programs.items()})
        if args.reuse_validation:
            validation_path = Path(prior.get("validation_source", previous / "validation"))
            if digest(out / "parameters.json") != digest(previous / "parameters.json"):
                raise ValueError("Replayed parameters differ from the validation selection")
            results = json.loads((validation_path / "summary.json").read_text())
            expected_calls = len(parts["validation"]) * config["latency_repeats"]
            if set(results) != set(programs) or any(
                row["calls"] != expected_calls
                or row["timed_compile_changes"]
                or row.get("fid_reference_count") != len(parts["validation"])
                for row in results.values()
            ):
                raise ValueError("Saved validation does not contain a complete measured result for every method")
            state["validation_source"] = str(validation_path)
            state["validation_gpu_uuid"] = prior.get("validation_gpu_uuid", prior["gpu_uuid"])
            state["validation_summary_sha256"] = digest(validation_path / "summary.json")
            (out / "validation").mkdir()
        else:
            results = measure_stage(
                "validation", programs, pipes, config, parts["validation"], warm, metrics, out / "validation", deadline
            )
            score_stage(results, args.references / "validation", parts["validation"], out / "validation", deadline)
        save_summary(out / "validation", results)
        frontier = [k for k in results if is_efficient(results, k)]
        finalists = {BASE, "quant_4", ORIGINAL, *frontier}
        for name in frontier:
            steps = results[name]["steps"]
            if steps < 4:
                finalists.update((f"quant_{steps}", f"qsched_{steps}"))
        test_programs = {k: v for k, v in programs.items() if k in finalists}
        write_json(
            out / "selection.json",
            {
                "criterion": "validation mean JAQ versus synchronized end-to-end latency",
                "frontier": frontier,
                "finalists": list(test_programs),
            },
        )
        if args.reuse_validation and digest(out / "selection.json") != digest(previous / "selection.json"):
            raise ValueError("Held-out finalists differ from the original validation selection")
        write_json(out / "metadata.json", state)
        test = measure_stage(
            "test", test_programs, pipes, config, parts["test"], warm, metrics, out / "test", deadline
        )
        score_stage(test, args.references / "test", parts["test"], out / "test", deadline)
        save_summary(out / "test", test)
        del search, metrics
        pipes.clear()
        gc.collect()
        torch.cuda.empty_cache()
        memory = measure_memory(config, programs, compiled, warm, out / "standalone_memory", deadline)
        for table, split_name in ((results, "validation"), (test, "test")):
            for name, row in table.items():
                row["peak_standalone_mib"] = memory[name]
            save_summary(out / split_name, table)
        state["status"] = "complete"
    except KeyboardInterrupt:
        state["status"] = "cancelled"
        raise
    except Exception:
        state["status"] = "failed"
        state["error"] = traceback.format_exc()
        raise
    finally:
        state["gpu_session_seconds"] = time.monotonic() - start
        write_json(out / "metadata.json", state)
        render(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--references", type=Path, default=Path("outputs/preparation/references"))
    parser.add_argument("--resume-search-from", type=Path)
    parser.add_argument("--reuse-validation", action="store_true")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=(
            "auto",
            "w8a8_transformer_blocks_compile",
            "w8a8_eager",
            "w4a8_eager",
            "w8a8_compile",
            "w4a8_compile",
        ),
    )
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if args.reuse_validation and not args.resume_search_from:
        parser.error("--reuse-validation requires --resume-search-from")
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "source").mkdir()
    for source in Path(".").glob("*.py"):
        shutil.copy2(source, args.output / "source" / source.name)
    write_json(args.output / "config.json", config)
    run(args, config, args.output)


if __name__ == "__main__":
    main()
