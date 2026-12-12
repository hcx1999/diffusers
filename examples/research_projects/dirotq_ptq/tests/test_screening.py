from pathlib import Path

import numpy as np
from score_screening import bootstrap
from screening_plan import build_plan, normalized


def test_prompt_split_is_disjoint_and_balanced():
    plan = build_plan(Path(__file__).resolve().parents[1] / "work/DiRotQ")
    calibration = {normalized(item["prompt"]) for item in plan["calibration"]}
    evaluation = {normalized(item["prompt"]) for item in plan["evaluation"]}
    assert len(calibration) == 128
    assert len(evaluation) == 200
    assert not calibration & evaluation
    assert all(
        sum(item["category"] == category for item in plan["evaluation"]) == 20
        for category in {item["category"] for item in plan["evaluation"]}
    )


def test_paired_bootstrap_does_not_add_baseline_variation_to_constant_difference():
    baseline = np.arange(200)
    difference = (baseline + 0.25) - baseline
    result = bootstrap(difference, np.repeat(np.arange(10), 20))
    assert result == {"mean": 0.25, "ci95": [0.25, 0.25]}
