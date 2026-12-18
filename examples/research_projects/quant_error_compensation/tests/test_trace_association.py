import copy
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import inspect_fp8_trace


def events():
    return [
        {"name": "Torch-Compiled Region: 0/0", "cat": "cpu_op", "pid": 10, "tid": 10, "ts": 100, "dur": 100},
        {
            "name": "aten::_scaled_mm",
            "cat": "cpu_op",
            "pid": 10,
            "tid": 10,
            "ts": 120,
            "dur": 3,
            "args": {
                "External id": 9,
                "Input type": ["c10::Float8_e4m3fn"] * 2,
                "Input Dims": [[2, 256], [256, 1536]],
            },
        },
        {"name": "nvjet_test_gemm", "cat": "kernel", "args": {"External id": 9, "device": 0}},
    ]


def test_fp8_dtype_kernel_and_compiled_region_are_the_same_execution():
    result = inspect_fp8_trace(events(), require_compiled=True)
    assert result["coverage"] == {"scaled_mm": 1, "with_cuda_kernel": 1, "inside_compiled_region": 1}
    assert result["fp8_cuda_kernels"] == ["nvjet_test_gemm"]


@pytest.mark.parametrize("change", ["unrelated_kernel", "unrelated_region", "memset_only"])
def test_unrelated_compilation_or_gpu_activity_cannot_certify_fp8(change):
    trace = copy.deepcopy(events())
    if change == "unrelated_kernel":
        trace[-1]["args"]["External id"] = 123
    elif change == "unrelated_region":
        trace[0]["tid"] = 999
    else:
        trace[-1]["cat"] = "gpu_memset"
        trace[-1]["name"] = "Memset (Device)"
    with pytest.raises(ValueError):
        inspect_fp8_trace(trace, require_compiled=True)
