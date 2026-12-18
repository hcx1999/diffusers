import copy
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import assert_comparable, make_splits, scheduler_signature, validate_manifest


def manifest():
    return {
        "dataset_id": "nateraw/parti-prompts",
        "revision": "fixed",
        "splits": make_splits([{"Prompt": f"text {i}"} for i in range(400)], 17),
    }


def test_truncated_formal_or_overlapping_calibration_rejected():
    good = manifest()
    validate_manifest(good)
    short = copy.deepcopy(good)
    short["splits"]["formal"].pop()
    with pytest.raises(ValueError):
        validate_manifest(short)
    overlap = copy.deepcopy(good)
    overlap["splits"]["formal"][0] = overlap["splits"]["calibration"][0]
    with pytest.raises(ValueError):
        validate_manifest(overlap)


def test_changed_environment_rejected():
    a = {
        "config": {},
        "manifest_sha256": "x",
        "split": "debug",
        "limit": None,
        "environment": {"versions": {"torch": "2.9.1"}},
        "source_sha256": {"backend.py": "x"},
    }
    b = copy.deepcopy(a)
    b["environment"]["versions"]["torch"] = "2.8.0"
    with pytest.raises(ValueError):
        assert_comparable(a, b, {("p", 42)}, {("p", 42)})
    b = copy.deepcopy(a)
    b["source_sha256"]["backend.py"] = "different"
    with pytest.raises(ValueError):
        assert_comparable(a, b, {("p", 42)}, {("p", 42)})


def test_scheduler_metadata_order_is_not_a_sampling_change():
    a = {
        "scheduler_class": "FlowMatchEulerDiscreteScheduler",
        "scheduler": {"shift": 1.0, "_use_default_values": ["a", "b"]},
    }
    b = copy.deepcopy(a)
    b["scheduler"]["_use_default_values"].reverse()
    assert scheduler_signature(a) == scheduler_signature(b)
    b["scheduler"]["shift"] = 3.0
    assert scheduler_signature(a) != scheduler_signature(b)
