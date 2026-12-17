"""Offline precision search. No old validation/test rows in fitting."""
from pathlib import Path
import csv, itertools, json, math, random, statistics as st, time
import torch as t
from torch.distributions import Categorical


t.set_num_threads(1)
t.manual_seed(41)
root = Path(__file__).resolve().parent / "data"
out = root.parent / "replay"
out.mkdir(exist_ok=True)
cal = json.loads((root / "calibration.json").read_text())
S = list(itertools.combinations(range(1, 21), 4))
index = {s: i for i, s in enumerate(S)}
X = t.zeros(len(S), 20)
for j, s in enumerate(S):
    X[j, t.tensor(s) - 1] = 1
pairs = t.combinations(t.arange(20))
P = X[:, pairs[:, 0]] * X[:, pairs[:, 1]]
F = t.cat([X, P * 0.4], 1)
prior = X @ t.tensor(cal["bias"]) * 0.85
top = index[tuple(cal["top4"])]
assert int(prior.argmax()) == top and len(S) == 4845


def history():
    table = {
        (r["seed"], index[tuple(r["steps"])]): r["l2"]
        for r in map(json.loads, (root / "history.jsonl").read_text().splitlines())
    }
    assert len(table) == 645
    return table, dict(
        unique=len(table),
        schedules=len({j for _, j in table}),
        seeds=len({s for s, _ in table}),
    )


def critic(table):
    # Within-seed centering removes image difficulty. Ridge shrinkage on pairs.
    A = []
    Y = []
    for seed in sorted({s for s, _ in table}):
        ids, y = zip(*[(i, e) for (s, i), e in table.items() if s == seed])
        a = F[list(ids)]
        y = t.tensor(y)
        A.append(a - a.mean(0))
        Y.append(y - y.mean())
    a = t.cat(A)
    y = t.cat(Y)
    return t.linalg.solve(a.T @ a + 2 * t.eye(a.shape[1]), a.T @ y)


def search(live=False):
    if live:
        from benchmark import run, b

        b.setup("fast")
        generator = t.Generator().manual_seed(41)
        (out / "explore.jsonl").write_text("")
    replay = list(map(json.loads, (root / "explore.jsonl").read_text().splitlines()))
    assert len(replay) == 96
    table, audit = history()
    model = critic(table)
    pred = -(F @ model)
    pred = (pred - pred.mean()) / pred.std()
    theta = t.zeros(F.shape[1], requires_grad=True)
    opt = t.optim.Adam([theta], lr=0.04)
    # Model-based warm start: exact expected proxy reward, KL to TMPDiff prior.
    p0 = prior.log_softmax(0)
    for _ in range(60):
        lp = (prior + F @ theta).log_softmax(0)
        loss = (lp.exp() * (0.55 * (lp - p0) - pred)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    initial = (prior + F @ theta).detach()
    print("proxy", S[int(pred.argmax())], "warm", S[int(initial.argmax())], flush=True)
    opt = t.optim.Adam([theta], lr=0.05)
    seen = set()
    # Reproduce the original update with saved on-policy draws. Do not resample.
    for step, row in enumerate(replay):
        assert (
            row["seed"] == 520000 + step and len(row["actions"]) == len(row["l2"]) == 4
        )
        dist = Categorical(logits=prior + F @ theta)
        if live:
            ids = t.multinomial(dist.probs, 4, replacement=True, generator=generator)
            seed = 520000 + step
            ref = run(seed, range(1, 21))[0]
            schedules = [S[i] for i in ids.tolist()]
            row = dict(
                seed=seed,
                actions=schedules,
                l2=[float((run(seed, s)[0] - ref).norm()) for s in schedules],
            )
            with (out / "explore.jsonl").open("a") as file:
                print(json.dumps(row), file=file)
        else:
            ids = t.tensor([index[tuple(s)] for s in row["actions"]])
        seen.update(ids.tolist())
        costs = row["l2"]
        rewards = -t.tensor(costs)
        adv = (rewards - rewards.mean()) * 4 / 3
        kl = (dist.probs * (dist.logits - initial.log_softmax(0))).sum()
        loss = -(adv * dist.log_prob(ids)).mean() + 0.1 * kl
        opt.zero_grad()
        loss.backward()
        t.nn.utils.clip_grad_norm_([theta], 1.0)
        opt.step()
    logits = (prior + F @ theta).detach()
    assert logits.softmax(0).min() > 0
    order = logits.argsort(descending=True).tolist()
    candidates = order[:4]
    print("ranked", [S[i] for i in candidates], flush=True)
    audit.update(
        proxy=S[int(pred.argmax())],
        warm=S[int(initial.argmax())],
        explored=len(seen),
        ranked=[S[i] for i in candidates],
    )
    (out / "search.json").write_text(json.dumps(audit, indent=2))
    t.save(dict(theta=theta.detach(), logits=logits, critic=model), out / "search.pt")
    if live:
        return
    saved = t.load(
        root.parent / "results/search.pt", map_location="cpu", weights_only=True
    )
    print("Max logit difference:", float((saved["logits"] - logits).abs().max()))
    assert (
        list(map(list, audit["ranked"]))
        == json.loads((root.parent / "results/search.json").read_text())["ranked"]
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    search(p.parse_args().live)
