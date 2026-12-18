import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import GPUContentionError, require_single_gpu_process


def test_gpu_guard_accepts_our_single_context():
    require_single_gpu_process([123])


@pytest.mark.parametrize("pids", [[], [123, 456]])
def test_gpu_guard_rejects_missing_or_competing_contexts(pids):
    with pytest.raises(GPUContentionError):
        require_single_gpu_process(pids)
