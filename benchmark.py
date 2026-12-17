"""Optional fresh MPS sampling, not required for CPU replay."""
import argparse, csv, json, random, time
from pathlib import Path
import torch as t
import backend as b

here = Path(__file__).resolve().parent


@t.no_grad()
def run(seed, steps):
    b.s.set_timesteps(20)
    b.calls = 0
    t.mps.synchronize()
    start = time.perf_counter()
    x = (
        t.randn(1, 3, 64, 64, generator=t.Generator().manual_seed(seed))
        .half()
        .to("mps")
    )
    for i, ts in enumerate(b.s.timesteps, 1):
        b.high = i in steps
        x = b.s.step(b.m(x, ts).sample, ts, x, eta=0).prev_sample
    t.mps.synchronize()
    dt = 1000 * (time.perf_counter() - start)
    assert b.calls == (20 - len(steps)) * len(b.layers) and t.isfinite(x).all()
    return x.float().cpu(), dt


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=1)
    args = p.parse_args()
    assert 1 <= args.count <= 64
    b.setup("fast")
    run(9999, [1, 2, 3, 4])
    labels = json.loads((here / "results/schedule.json").read_text())["labels"]
    jobs = ["fp16", labels["first"], labels["topk"], labels["pick"]]
    dest = here / "replay"
    dest.mkdir(exist_ok=True)
    with (dest / "test.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "schedule", "l2", "ms"])
        for seed in range(950000, 950000 + args.count):
            order = jobs.copy()
            random.Random(seed).shuffle(order)
            res = {
                k: run(
                    seed, range(1, 21) if k == "fp16" else list(map(int, k.split("-")))
                )
                for k in order
            }
            for k, (x, ms) in res.items():
                w.writerow([seed, k, float((x - res["fp16"][0]).norm()), ms])
    print(dest / "test.csv")
