"""CPU-only schedule and acceptance rules for paired stability experiments."""

import math
import random
import statistics


def validate_warmup(before, after, unimplemented_delta):
    if after.get("stats:unique_graphs", 0) <= before.get("stats:unique_graphs", 0):
        raise ValueError("Warmup did not establish a compiled graph for this variant")
    if any(unimplemented_delta.values()):
        raise ValueError("Unsupported compiler fallback observed during warmup")


def make_schedule(cases, order_seed):
    if len(cases) % 2 or not cases or len({(c["id"], c["seed"]) for c in cases}) != len(cases):
        raise ValueError("Require a nonempty even number of distinct cases")
    rng = random.Random(order_seed)
    shuffled = list(cases)
    rng.shuffle(shuffled)
    orders = [["A", "B"] for _ in range(len(cases) // 2)] + [["B", "A"] for _ in range(len(cases) // 2)]
    rng.shuffle(orders)
    return [{"case": case, "order": order} for case, order in zip(shuffled, orders)]


def timing_stats(values):
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("Require positive finite latency observations")
    ordered = sorted(values)
    median = statistics.median(values)
    return {
        "n": len(values),
        "mean_s": statistics.mean(values),
        "std_s": statistics.stdev(values) if len(values) > 1 else 0.0,
        "median_s": median,
        "p95_s": ordered[math.ceil(0.95 * len(values)) - 1],
        "min_s": ordered[0],
        "max_s": ordered[-1],
        "over_5s": sum(v > 5 for v in values),
        "over_10s": sum(v > 10 for v in values),
        "over_3x_median": sum(v > 3 * median for v in values),
    }


def summarize_round(rows, cases):
    expected = {(c["id"], c["seed"], group) for c in cases for group in ("A", "B")}
    found = {(r["id"], r["seed"], r["group"]) for r in rows}
    if found != expected or len(rows) != len(expected):
        raise ValueError("Incomplete or duplicate matched pairs")
    if any(r["compiler_delta"] for r in rows):
        raise ValueError("Timed compilation changed; this round is not comparable")
    hashes = {r["compiler_sha256"] for r in rows}
    if len(hashes) != 1 or not next(iter(hashes)):
        raise ValueError("Actual compiler configurations differ")
    if any(r["gpu_process_count_before"] != 1 or r["gpu_process_count_after"] != 1 for r in rows):
        raise ValueError("GPU competitor observed")
    groups = {g: timing_stats([r["latency_s"] for r in rows if r["group"] == g]) for g in ("A", "B")}
    reduction = 1 - groups["B"]["mean_s"] / groups["A"]["mean_s"]
    by_key = {(r["id"], r["seed"], r["group"]): r for r in rows}
    wins = sum(
        by_key[c["id"], c["seed"], "B"]["latency_s"] < by_key[c["id"], c["seed"], "A"]["latency_s"] for c in cases
    )
    return {
        "groups": groups,
        "speedup": groups["A"]["mean_s"] / groups["B"]["mean_s"],
        "mean_latency_reduction": reduction,
        "median_speedup": groups["A"]["median_s"] / groups["B"]["median_s"],
        "p95_speedup": groups["A"]["p95_s"] / groups["B"]["p95_s"],
        "paired_fp8_faster_count": wins,
        "passes_project_gate": reduction >= 0.05 or math.isclose(reduction, 0.05, abs_tol=1e-12),
    }
