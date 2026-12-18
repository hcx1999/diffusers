"""Scheduler-only calibration with equal continuation budgets."""

import itertools
import json
import random
import statistics
from pathlib import Path

import numpy as np
from runtime import guard, image_call
from schedule import Schedule


def default_timesteps(steps):
    return tuple(int(t) - 1 for t in np.arange(1000, 0, -1000 / steps).round())


class Search:
    def __init__(self, pipe, config, cases, metrics, output, deadline, replay=None):
        self.pipe, self.config, self.cases, self.metrics = pipe, config, cases, metrics
        self.output, self.deadline = Path(output), deadline
        self.text = None
        self.rng = random.Random(config["search_seed"])
        self.replay = {}
        self.reused = 0
        if replay is not None:
            for line in Path(replay).read_text().splitlines():
                entry = json.loads(line)
                key = (entry["method"], entry["trial"])
                values = [score["jaq"] for score in entry["scores"]]
                if key in self.replay or len(values) != len(cases) or statistics.mean(values) != entry["jaq"]:
                    raise ValueError(f"Invalid recorded search trial {key}")
                self.replay[key] = entry

    def objective(self, name, trial, schedule):
        self.deadline()
        entry = self.replay.get((name, trial))
        if entry is not None:
            if entry["schedule"] != json.loads(json.dumps(schedule.to_dict())):
                raise ValueError(f"Recorded schedule differs for {name} trial {trial}")
            self.reused += 1
            return self.record(entry, "reused ")
        if self.text is None:
            self.text = self.metrics.text_features([x["prompt"] for x in self.cases])
        scores = []
        batch = self.config["search_batch"]
        for i in range(0, len(self.cases), batch):
            guard()
            imgs = image_call(self.pipe, self.config, self.cases[i : i + batch], schedule)
            scores.extend(self.metrics.score(imgs, self.text[i : i + batch]))
            guard()
        values = [r["jaq"] for r in scores]
        mean = statistics.mean(values)
        return self.record(
            {"method": name, "trial": trial, "schedule": schedule.to_dict(), "jaq": mean, "scores": scores}
        )

    def record(self, entry, prefix=""):
        with (self.output / "search.jsonl").open("a") as f:
            f.write(json.dumps(entry, allow_nan=False) + "\n")
        print(f"{prefix}{entry['method']} trial={entry['trial']} calibration_JAQ={entry['jaq']:.5f}", flush=True)
        return entry["jaq"]

    def grid(self, steps):
        points = np.linspace(0.8, 1.2, self.config["coarse_grid"])
        best = None
        for i, (sample, model) in enumerate(itertools.product(points, repeat=2)):
            schedule = Schedule.linear((sample, 1.0, model, 1.0), steps)
            value = self.objective(f"q_grid_{steps}", i, schedule)
            if best is None or value > best[0]:
                best = (value, schedule)
        return best[1]

    def refine(self, name, initial, mode, budget=None):
        budget = budget or self.config["refinement_trials"]
        steps = len(initial.sample)
        ts = initial.timesteps or default_timesteps(steps)
        init = {
            "endpoints": [initial.sample[0], initial.sample[-1], initial.model[0], initial.model[-1]],
            "independent": [*initial.sample, *initial.model],
            "times": list(ts[1:]),
            "joint": [*initial.sample, *initial.model, *ts[1:]],
        }[mode]
        coefficient_count = {"endpoints": 4, "independent": 2 * steps, "times": 0, "joint": 2 * steps}[mode]

        def build(params):
            cf = params[:coefficient_count]
            if mode == "endpoints":
                return Schedule.linear(cf, steps)
            times = None
            if mode in ("times", "joint"):
                times = (999, *sorted((int(x) for x in params[coefficient_count:]), reverse=True))
            sample, model = (tuple(cf[:steps]), tuple(cf[steps:])) if cf else (initial.sample, initial.model)
            return Schedule(sample, model, times)

        best = init
        best_score = self.objective(name, 0, build(best))
        for trial in range(1, budget):
            fraction = 1 - trial / budget
            candidate = best.copy()
            # Bounded (1+1) evolutionary search. Use the same trial count per arm.
            while candidate == best:
                candidate = [
                    min(1.2, max(0.8, x + self.rng.gauss(0, 0.025 + 0.055 * fraction)))
                    if i < coefficient_count
                    else min(950, max(30, round(x + self.rng.gauss(0, 20 + 70 * fraction))))
                    for i, x in enumerate(best)
                ]
                times = candidate[coefficient_count:]
                if len(times) != len(set(times)):
                    candidate = best.copy()
            score = self.objective(name, trial, build(candidate))
            if score > best_score:
                best, best_score = candidate, score
        return build(best)
