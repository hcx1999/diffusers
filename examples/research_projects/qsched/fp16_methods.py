"""Search FP16 sampling schedules and freeze the independent test shortlist."""

import gc
import json
import random
import shutil
import statistics
import time

import torch
from fp16_metrics import FewStepMetrics
from fp16_schedule import FewStepSchedule
from protocol import digest, write_json
from runtime import guard, image_call
from search import default_timesteps


TRIALS = 12
QUALITY = {"clipscore": 1, "hpsv2_1": 1, "fid_subset": -1}


def make_schedule(parameters, steps, mode):
    if mode == "linear" and steps > 1:
        return FewStepSchedule.linear(parameters, steps)
    sample, model = (1.0,) * steps, (1.0,) * steps
    times = None
    if mode != "time":
        sample, model = tuple(parameters[:steps]), tuple(parameters[steps : 2 * steps])
    if mode in ("time", "joint"):
        moving = parameters if mode == "time" else parameters[2 * steps :]
        times = tuple(sorted(moving, reverse=True))
        if steps > 1:
            times = (999, *times)
        if len(set(times)) != steps:
            return None
    return FewStepSchedule(sample, model, times)


def initial_parameters(steps, mode, coefficient, timeline):
    timeline = timeline or default_timesteps(steps)
    variables = timeline if steps == 1 else timeline[1:]
    if mode == "time":
        return list(variables)
    if mode == "linear" and steps > 1:
        return [coefficient.sample[0], coefficient.sample[-1], coefficient.model[0], coefficient.model[-1]]
    values = [*coefficient.sample, *coefficient.model]
    if mode == "joint":
        values.extend(variables)
    return values


def search_arm(calibration, steps, mode, coefficient, timeline=None):
    name = f"{mode}_{steps}"
    seed = calibration.config["search_seed"] + steps
    rng = random.Random(seed)
    neutral = initial_parameters(steps, mode, FewStepSchedule.ones(steps), None)
    initial = initial_parameters(steps, mode, coefficient, timeline)
    bounds = []
    for value in neutral:
        if type(value) is int:
            bounds.append((875, 999, int) if steps == 1 else (30, 950, int))
        else:
            bounds.append((0.8, 1.2, float))

    history = []
    seen = set()
    for trial in range(TRIALS):
        for attempt in range(200):
            if trial == 0:
                parameters = neutral
            elif trial == 1 and initial != neutral:
                parameters = initial
            else:
                best_two = sorted(history, key=lambda item: item[0], reverse=True)[:2]
                center = best_two[attempt % len(best_two)][1]
                if trial < TRIALS // 2:
                    parameters = [rng.uniform(low, high) for low, high, _ in bounds]
                    if trial % 2 == 0:
                        index = rng.randrange(len(bounds))
                        parameters = [v if i == index else center[i] for i, v in enumerate(parameters)]
                else:
                    parameters = [rng.gauss(value, (high - low) / 7) for value, (low, high, _) in zip(center, bounds)]
                parameters = [
                    cast(round(min(high, max(low, value)), 4 if cast == float else 0))
                    for value, (low, high, cast) in zip(parameters, bounds)
                ]
            schedule = make_schedule(parameters, steps, mode)
            if schedule is not None and schedule not in seen:
                break
        else:
            raise RuntimeError(f"No distinct legal candidate for {name} trial {trial}")
        seen.add(schedule)
        score = calibration.evaluate(name, trial, schedule, seed)
        history.append((score, parameters, schedule))
    return max(history, key=lambda item: item[0])


class Calibration:
    def __init__(self, pipe, config, cases, output, deadline):
        self.pipe = pipe
        self.config = config
        self.cases = cases
        self.output = output
        self.deadline = deadline
        self.cache = {}
        guard()
        self.metrics = FewStepMetrics()
        self.text = self.metrics.text_features([case["prompt"] for case in cases])
        write_json(
            output / "calibration_protocol.json",
            {
                "objective": "mean(AQ-MAP + 2 * HPSv2.1)",
                "trials_per_arm": TRIALS,
                "prompts": [case["id"] for case in cases],
                "batch_size": config["search_batch"],
                "image_seed": config["image_seed"],
                "search_seed_base": config["search_seed"],
                "aq_sha256": digest(self.metrics.jaq.aq_checkpoint),
                "hpsv2_1_sha256": digest(self.metrics.jaq.hps_checkpoint),
            },
        )

    def evaluate(self, name, trial, schedule, seed):
        self.deadline()
        start = time.perf_counter()
        reused = schedule in self.cache
        generation = 0.0
        if not reused:
            rows = []
            batch_size = self.config["search_batch"]
            for i in range(0, len(self.cases), batch_size):
                self.deadline()
                guard()
                batch = self.cases[i : i + batch_size]
                torch.cuda.synchronize()
                before = time.perf_counter()
                images = image_call(self.pipe, self.config, batch, schedule)
                torch.cuda.synchronize()
                generation += time.perf_counter() - before
                scores = self.metrics.calibration_scores(
                    images, self.text[i : i + len(batch)], [case["prompt"] for case in batch]
                )
                rows.extend(
                    {**row, "case": case["id"], "seed": case["seed"]} for row, case in zip(scores, batch, strict=True)
                )
                guard()
            self.cache[schedule] = rows
        rows = self.cache[schedule]
        result = {
            "method": name,
            "trial": trial,
            "schedule": schedule.to_dict(),
            "search_seed": seed,
            "reused": reused,
            "generation_seconds": generation,
            "wall_seconds": time.perf_counter() - start,
            "scores": rows,
            **{key: statistics.mean(row[key] for row in rows) for key in ("jaq", "aqmap", "hpsv2_1", "clipscore")},
        }
        with (self.output / "search.jsonl").open("a") as log:
            log.write(json.dumps(result, allow_nan=False) + "\n")
        print(f"search {name} {trial + 1}/{TRIALS}: JAQ {result['jaq']:.5f}", flush=True)
        return result["jaq"]


def shortlist(results):
    """Select by quality ranks within each step count, retaining a neutral fallback."""
    selection = {}
    for steps in (3, 2, 1):
        baseline = f"fp16_{steps}"
        group = {name: row for name, row in results.items() if row["steps"] == steps}
        ranks = dict.fromkeys(group, 0)
        wins = dict.fromkeys(group, 0)
        for metric, direction in QUALITY.items():
            for name, row in group.items():
                score = row[metric] * direction
                wins[name] += score > group[baseline][metric] * direction
                ranks[name] += 1 + sum(other[metric] * direction > score for other in group.values())
        eligible = [name for name in group if wins[name] >= 2 and ranks[name] < ranks[baseline]]
        best = min(
            eligible, key=lambda name: (ranks[name], -wins[name], group[name]["mean_s"], name), default=baseline
        )
        selection[str(steps)] = {"selected": best, "rank_sum": ranks, "quality_metrics_improved": wins}
    return selection


def calibrate(programs, pipe, config, parts, output, deadline):
    calibration = Calibration(pipe, config, parts["calibration"], output, deadline)
    for steps in (1, 2, 3):
        neutral = FewStepSchedule.ones(steps)
        coeff = search_arm(calibration, steps, "linear", neutral)
        programs[f"linear_{steps}"] = ("fp16", coeff[2])
        if steps == 3:
            independent = search_arm(calibration, steps, "independent", neutral)
            programs[f"independent_{steps}"] = ("fp16", independent[2])
            coeff = max(coeff, independent, key=lambda item: item[0])
        timeline = search_arm(calibration, steps, "time", neutral)[2]
        programs[f"time_{steps}"] = ("fp16", timeline)
        if steps > 1:
            joint = search_arm(calibration, steps, "joint", coeff[2], timeline.timesteps)
            programs[f"joint_{steps}"] = ("fp16", joint[2])
    del calibration
    gc.collect()
    torch.cuda.empty_cache()


def restore_schedule(spec):
    times = None if spec["timesteps"] is None else tuple(spec["timesteps"])
    return FewStepSchedule(tuple(spec["sample"]), tuple(spec["model"]), times)


def run_methods(programs, pipe, config, parts, output, deadline, evaluate, calibration_from=None):
    started = time.monotonic()
    if calibration_from is None:
        calibrate(programs, pipe, config, parts, output, deadline)
    else:
        from fp16_audit import audit_search

        parameters = json.loads((calibration_from / "parameters.json").read_text())
        audit_search(calibration_from, parts, parameters)
        for name, spec in parameters.items():
            programs[name] = ("fp16", restore_schedule(spec))
        for name in ("search.jsonl", "calibration_protocol.json"):
            shutil.copy2(calibration_from / name, output / name)
        print(f"Reused audited calibration from {calibration_from}", flush=True)
    parameters = {name: program.to_dict() for name, (_, program) in programs.items()}
    write_json(output / "parameters.json", parameters)
    validation_started = time.monotonic()
    results = evaluate("methods", programs, pipe, config, parts, output, deadline)
    selection = shortlist(results)
    keep = [f"fp16_{steps}" for steps in (4, 3, 2, 1)]
    for row in selection.values():
        if row["selected"] not in keep:
            keep.append(row["selected"])
    write_json(
        output / "selection.json",
        {
            "decision_rule": "At least two of CLIPScore, HPSv2.1 and subset FID improved vs same-step neutral, "
            "with strictly better sum of within-step ranks. Ties use number of improved metrics and mean latency.",
            "within_steps": selection,
            "test_parameters": {name: parameters[name] for name in keep},
            "test_order": keep,
            "splits_sha256": digest(output / "splits.json"),
            "estimated_test_generation_seconds": sum(results[name]["mean_s"] for name in keep)
            * config["test_count"]
            * config["latency_repeats"],
            "validation_seconds": time.monotonic() - validation_started,
            "calibration_seconds": validation_started - started,
        },
    )


def run_test(programs, pipe, config, parts, output, previous, deadline, evaluate, test_from=None):
    selection = json.loads((previous / "selection.json").read_text())
    if selection["splits_sha256"] != digest(output / "splits.json"):
        raise ValueError("Frozen shortlist uses different splits")
    frozen_programs = json.loads((previous / "parameters.json").read_text())
    programs.clear()
    for name in selection["test_order"]:
        spec = selection["test_parameters"][name]
        if spec != frozen_programs[name]:
            raise ValueError(f"Test configuration differs from validated parameters for {name}")
        programs[name] = ("fp16", restore_schedule(spec))
    write_json(output / "selection.json", selection)
    write_json(output / "parameters.json", selection["test_parameters"])
    replay = test_from / "test" if test_from else None
    evaluate("test", programs, pipe, config, parts, output, deadline, replay=replay)
