import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import trace_fp8_operands


def event(dtype="c10::Float8_e4m3fn"):
    return {
        "name": "aten::_scaled_mm",
        "args": {
            "Input type": [dtype, dtype, "float", "float"],
            "Input Dims": [[2, 256], [256, 1536], [1, 1], [1, 1]],
        },
    }


def test_native_profiler_dtype_metadata_establishes_fp8_operands():
    records = trace_fp8_operands([{"name": "aten::mm"}, event()])
    assert len(records) == 1
    assert records[0]["a_dtype"] == "c10::Float8_e4m3fn"
    assert records[0]["a_shape"] == [2, 256]


@pytest.mark.parametrize("events", [[], [event("c10::Half")], [{"name": "aten::_scaled_mm", "args": {}}]])
def test_missing_or_high_precision_compute_is_rejected(events):
    with pytest.raises(ValueError):
        trace_fp8_operands(events)
