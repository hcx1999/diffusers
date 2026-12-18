import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import reserved_method, validate_records


def test_reserved_compensation_methods_do_not_fabricate_results():
    for group in ("C", "D"):
        with pytest.raises(NotImplementedError):
            reserved_method(group)


def test_missing_duplicate_or_changed_repeat_rejected():
    expected = [{"id": "p0", "prompt": "a cat", "seed": 42}]
    good = [{**expected[0], "repeat": r, "latency_s": 1.0} for r in range(3)]
    validate_records(good, expected, 3)
    with pytest.raises(ValueError):
        validate_records(good[:-1], expected, 3)
    with pytest.raises(ValueError):
        validate_records(good + [good[0]], expected, 3)
    with pytest.raises(ValueError):
        validate_records([{**r, "prompt": "different"} for r in good], expected, 3)
