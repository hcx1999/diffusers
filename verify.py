"""Recompute paired test metrics and validation racing using only the standard library."""
import csv, json, math, random, statistics as st
from pathlib import Path
from tmpdiff_bisection import schedule

here = Path(__file__).resolve().parent


def read(name):
    return json.loads((here / name).read_text())


def check():
    spec = read("results/schedule.json")
    curve = read("data/calibration.json")["mean"]
    baseline = schedule(20, 4, 4, lambda i: curve[i - 1])["high_steps"]
    assert "-".join(map(str, baseline)) == spec["labels"]["topk"]
    cache = {}
    for file in ["validation", "val_new"]:
        for r in map(
            json.loads, (here / f"data/{file}.jsonl").read_text().splitlines()
        ):
            cache.setdefault(r["seed"], {}).update(r["l2"])
    ids = sorted(cache)
    assert ids == list(range(600000, 600048))
    random.Random(41).shuffle(ids)
    live = spec["pool"]
    calls = 0
    for n, keep, stage in zip([16, 32, 48], [3, 2, 1], spec["stages"]):
        calls += 16 * len(live)
        means = {k: st.mean(cache[i][k] for i in ids[:n]) for k in live}
        live = sorted(live, key=means.get)[:keep]
        assert live == stage["keep"]
    assert calls == 176 and live == [spec["labels"]["pick"]]
    print("Racing:", live, "calls:", calls)
    with (here / "results/test.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 256
    summary = read("results/summary.json")
    errors = {}
    times = {}
    for k in ["fp16", "1-2-3-4", "2-3-4-5", "2-3-4-6"]:
        group = sorted((r for r in rows if r["schedule"] == k), key=lambda r: r["seed"])
        assert [int(r["seed"]) for r in group] == list(range(950000, 950064))
        e = errors[k] = [float(r["l2"]) for r in group]
        ms = times[k] = st.median(float(r["ms"]) for r in group)
        psnr = (
            st.mean(20 * math.log10(2 * math.sqrt(3 * 64**2) / v) for v in e)
            if k != "fp16"
            else math.inf
        )
        assert math.isclose(st.mean(e), summary[k]["l2"]) and math.isclose(
            ms, summary[k]["ms"]
        )
        print(
            f'{k:10} L2={st.mean(e):.4f} PSNR={psnr:.2f} ms={ms:.2f} speedup={times["fp16"]/ms:.3f}'
        )
    d = [x - y for x, y in zip(errors[live[0]], errors[spec["labels"]["topk"]])]
    rng = random.Random(42)
    boot = sorted(
        sum(d[i] for i in rng.choices(range(64), k=64)) / 64 for _ in range(5000)
    )
    print("paired delta vs Top-K:", st.mean(d), "95% CI:", boot[124], boot[4874])
    assert [boot[124], boot[4874]] == summary[live[0]]["topk"]["ci"]


if __name__ == "__main__":
    check()
