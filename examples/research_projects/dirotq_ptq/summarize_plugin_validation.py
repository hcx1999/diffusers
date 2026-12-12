"""Summarize independent paired prompts separately from the short systems benchmarks."""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np
from screening_plan import fingerprint, normalized


def paired(values, categories):
    values = np.array(values)
    rng = np.random.default_rng(11)
    draws = np.zeros(10000)
    for cat in sorted(set(categories)):
        group = values[np.array(categories) == cat]
        draws += rng.choice(group, (len(draws), len(group))).sum(1)
    return {"mean": float(values.mean()), "ci95": np.percentile(draws / len(values), [2.5, 97.5]).tolist()}


def compare(records):
    modes = sorted({r["mode"] for r in records})
    return {m: mean(r["seconds"] for r in records if r["mode"] == m) for m in modes}


def main(root):
    def load(name):
        return json.loads((root / name).read_text())

    plan = load("../plan.json")
    prior = plan["calibration"] + plan["evaluation"]
    for i in range(2):
        prior += load(f"../native_benchmark/auto_eval_{i}.json")["records"]
    shards = [load(f"shard_{i}/result.json") for i in range(6)]
    assert all(
        s["status"] == "complete" and s["plan"] == fingerprint(plan) and s["count"] == len(s["records"])
        for s in shards
    )
    assert len({s["samples"] for s in shards}) == len({s["checkpoint"] for s in shards}) == 1
    rows = [r for s in shards for r in s["records"]]
    cats = [r["category"] for r in rows]
    assert sorted(Counter(cats).values()) == [50] * 10
    texts = {normalized(r["prompt"]) for r in rows}
    assert len(texts) == len({r["id"] for r in rows}) == 500
    assert not texts.intersection(normalized(r["prompt"]) for r in prior)
    quality = {mode: {k: mean(r[mode][k] for r in rows) for k in ("clip", "seconds")} for mode in ("fp16", "auto")}
    changes = [r["auto"]["clip"] - r["fp16"]["clip"] for r in rows]
    quality.update(
        clip_delta=paired(changes, cats),
        lpips=paired([r["lpips"] for r in rows], cats),
        saved_ms=paired([(r["fp16"]["seconds"] - r["auto"]["seconds"]) * 1000 for r in rows], cats),
        clip_drop_over_one=sum(x < -1 for x in changes),
        faster=sum(r["auto"]["seconds"] < r["fp16"]["seconds"] for r in rows),
    )
    shapes = [r for r in load("shapes.json") if not r["warmup"]]
    assert len(shapes) == 24
    sizes = {
        f"{s}x{b}": compare([r for r in shapes if r["size"] == s and r["batch"] == b])
        for s, b in sorted({(r["size"], r["batch"]) for r in shapes})
    }
    rt = load("runtime.json")
    ab = [r for r in load("ablation.json") if r["index"] >= 0]
    assert len(ab) == 32 and rt["complete"]
    stats = {
        "pairs": len(rows),
        "quality": quality,
        "shape_seconds": sizes,
        "ablation_seconds": compare(ab),
        "ablation_exact": all(r["exact"] for r in ab),
        "runtime_exact": all(r["rgb_exact"] for r in rt["records"]),
        "deploy_seconds": compare([r for r in rt["records"] if r["index"] >= 2]),
        "fresh_s": median(rt["fresh_s"]),
        "prepare_s": rt["prepare_s"],
        "reuse_s": median(rt["reuse_s"]),
        "peak_mib": {r["mode"]: r["peak"] / 2**20 for r in rt["records"] if r["index"] == 1},
    }
    (root / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
