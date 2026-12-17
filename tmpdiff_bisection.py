"""Independent reproduction of the scheduling part of Lewandowski et al.,
TMPDiff (arXiv:2603.14062), sec. 4.2–4.3, Algorithm 1. Not official code.
B counts all measured steps including anchors. K is fixed by our Mini budget.
Indices are 1-based execution steps. Ties prefer the earlier step/interval.
"""
import json
from pathlib import Path


def schedule(n, k, budget, measure):
    if not (n >= 4 and 3 <= budget <= n and 0 <= k <= n):
        raise ValueError("Require n>=4, 3<=budget<=n, 0<=k<=n")
    gains = {i: measure(i) for i in (1, n // 2, n)}
    while len(gains) < budget:
        ordered = sorted(gains)
        gaps = [(a, b) for a, b in zip(ordered, ordered[1:]) if b - a > 1]
        a, b = max(gaps, key=lambda pair: sum(gains[i] for i in pair) / 2)
        mid = (a + b) // 2
        gains[mid] = measure(mid)
    dense = gains.copy()
    ordered = sorted(gains)
    for a, b in zip(ordered, ordered[1:]):
        for i in range(a + 1, b):
            dense[i] = gains[a] + (gains[b] - gains[a]) * (i - a) / (b - a)
    high = sorted(sorted(dense, key=lambda i: (-dense[i], i))[:k])
    return dict(budget=budget, measured=list(gains), high_steps=high)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "data"
    cal = json.loads((root / "calibration.json").read_text())
    curve = cal["mean"]
    n = len(curve)
    rows = []
    for budget in range(3, n + 1):
        calls = []

        def query(i):
            calls.append(i)
            return curve[i - 1]

        row = schedule(n, 4, budget, query)
        assert len(calls) == len(set(calls)) == budget and len(row["high_steps"]) == 4
        rows.append(row)
        print(row)
    assert rows[-1]["high_steps"] == cal["top4"]
    assert rows == json.loads(
        (root.parent / "results/tmpdiff_bisection.json").read_text()
    )
