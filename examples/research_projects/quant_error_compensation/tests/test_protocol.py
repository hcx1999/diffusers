import copy
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import assert_comparable, make_splits, select_cases, validate_config


def config():
    return {
        "model_id": "stabilityai/stable-diffusion-3-medium-diffusers",
        "model_revision": "fixed-sha",
        "family": "sd3",
        "height": 1024,
        "width": 1024,
        "steps": 28,
        "guidance_scale": 7.0,
        "seeds": [42, 2026],
        "warmup": 2,
        "repeats": 3,
        "compile": False,
        "max_sequence_length": 256,
    }


def test_split_deduplication_and_no_calibration_leakage():
    rows = [{"Prompt": f"prompt {i}", "Category": "test"} for i in range(500)]
    rows.append({"Prompt": "prompt 0", "Category": "duplicate"})
    a = make_splits(rows, 17)
    assert a == make_splits(rows, 17)
    assert [len(a[k]) for k in ("calibration", "debug", "initial", "formal")] == [100, 20, 50, 200]
    texts = [r["prompt"] for part in a.values() for r in part]
    assert len(texts) == len(set(texts)) == 370
    assert len(select_cases(a, "formal", [42, 2026])) == 400


def test_insufficient_data_fails():
    with pytest.raises(ValueError):
        make_splits([{"Prompt": "only one"}], 17)


def test_comparison_rejects_changes_and_incomplete_pairs():
    a = {"config": config(), "manifest_sha256": "abc", "split": "formal", "limit": None}
    assert_comparable(a, copy.deepcopy(a), {("p", 42)}, {("p", 42)})
    b = copy.deepcopy(a)
    b["config"]["steps"] += 1
    with pytest.raises(ValueError, match="settings"):
        assert_comparable(a, b, {("p", 42)}, {("p", 42)})
    with pytest.raises(ValueError, match="paired"):
        assert_comparable(a, a, {("p", 42)}, set())
    b = copy.deepcopy(a)
    b["manifest_sha256"] = "other"
    with pytest.raises(ValueError):
        assert_comparable(a, b, {("p", 42)}, {("p", 42)})


@pytest.mark.parametrize("field,value", [("repeats", 0), ("warmup", 0), ("seeds", [42, 42]), ("height", 1000)])
def test_bad_settings_rejected(field, value):
    c = config()
    c[field] = value
    with pytest.raises(ValueError):
        validate_config(c)
