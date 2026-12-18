import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stability_protocol import make_schedule, summarize_round, validate_warmup


def cases(n=100):
    return [{"id": f"p{i}", "prompt": f"text {i}", "seed": 42} for i in range(n)]


def records(b=0.94):
    return [
        {
            "id": case["id"],
            "seed": case["seed"],
            "group": group,
            "latency_s": 1.0 if group == "A" else b,
            "compiler_delta": {},
            "compiler_sha256": "equal",
            "gpu_process_count_before": 1,
            "gpu_process_count_after": 1,
            "pair_index": i,
            "position": j,
        }
        for i, case in enumerate(cases())
        for j, group in enumerate(("A", "B"))
    ]


def test_schedule_is_balanced_reproducible_and_changes_across_rounds():
    first = make_schedule(cases(), 1701)
    assert first == make_schedule(cases(), 1701)
    assert first != make_schedule(cases(), 1702)
    assert sum(pair["order"] == ["A", "B"] for pair in first) == 50
    assert {pair["case"]["id"] for pair in first} == {c["id"] for c in cases()}
    assert all(sorted(pair["order"]) == ["A", "B"] for pair in first)


@pytest.mark.parametrize("b,passed", [(0.94, True), (0.95, True), (1 / 1.05, False), (1.0, False)])
def test_gate_means_five_percent_lower_latency_including_exact_boundary(b, passed):
    s = summarize_round(records(b), cases())
    assert s["passes_project_gate"] is passed
    assert s["groups"]["B"]["median_s"] == pytest.approx(b)
    assert s["groups"]["B"]["p95_s"] == pytest.approx(b)


def test_all_long_tails_remain_in_mean_and_can_fail_the_gate():
    rows = records()
    rows[1]["latency_s"] = 12.0
    s = summarize_round(rows, cases())
    assert s["groups"]["B"]["mean_s"] == pytest.approx((99 * 0.94 + 12) / 100)
    assert s["groups"]["B"]["over_5s"] == 1
    assert s["groups"]["B"]["over_10s"] == 1
    assert s["groups"]["B"]["over_3x_median"] == 1
    assert not s["passes_project_gate"]


@pytest.mark.parametrize("change", ["missing", "duplicate", "compiler", "config", "competition"])
def test_partial_or_unfair_observations_cannot_pass(change):
    rows = records()
    if change == "missing":
        rows.pop()
    if change == "duplicate":
        rows[-1] = rows[1].copy()
    if change == "compiler":
        rows[1]["compiler_delta"] = {"stats:unique_graphs": 1}
    if change == "config":
        rows[1]["compiler_sha256"] = "different"
    if change == "competition":
        rows[1]["gpu_process_count_after"] = 2
    with pytest.raises(ValueError):
        summarize_round(rows, cases())


def test_warmup_cannot_accept_an_installed_but_uncompiled_wrapper():
    with pytest.raises(ValueError):
        validate_warmup({"stats:unique_graphs": 1}, {"stats:unique_graphs": 1}, {})
    with pytest.raises(ValueError):
        validate_warmup({}, {"stats:unique_graphs": 1}, {"unsupported": 1})
    validate_warmup({}, {"stats:unique_graphs": 1}, {})
