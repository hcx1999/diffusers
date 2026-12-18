import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnostic_protocol import batch_statistics, select_tail_replay, trace_components


def test_replay_keeps_all_slow_rows_and_normal_boundary_controls():
    rows = [
        {"id": "same", "prompt": "same text", "seed": 42, "repeat": i, "latency_s": t}
        for i, t in enumerate([1.0, 9.0, 1.0, 8.0, 1.0])
    ]
    replay = select_tail_replay(rows)
    assert [r["source_record_index"] for r in replay] == [0, 1, 3, 4]
    assert [r["kind"] for r in replay] == ["control", "historical_slow", "historical_slow", "control"]


def test_batch_statistics_distinguish_batch_latency_and_throughput():
    result = batch_statistics([4.0, 6.0], 2)
    assert result["batch_latency_mean_s"] == 5.0
    assert result["amortized_s_per_image"] == 2.5
    assert result["images_per_second"] == 0.4


@pytest.mark.parametrize("times,batch", [([], 1), ([0.0], 1), ([1.0], 0)])
def test_invalid_timings_are_rejected(times, batch):
    with pytest.raises(ValueError):
        batch_statistics(times, batch)


def test_component_attribution_links_gpu_kernels_to_cpu_ranges_and_unions_overlap():
    events = [
        {"name": "QEC/text_encode", "cat": "user_annotation", "pid": 1, "tid": 1, "ts": 0, "dur": 10},
        {"name": "aten::mm", "pid": 1, "tid": 1, "ts": 1, "dur": 1, "args": {"External id": 2}},
        {"name": "Torch-Compiled Region: 0/0", "cat": "user_annotation", "pid": 1, "tid": 1, "ts": 10, "dur": 10},
        {"name": "aten::_scaled_mm", "pid": 1, "tid": 1, "ts": 11, "dur": 1, "args": {"External id": 3}},
        {"name": "text_mm", "cat": "kernel", "ts": 2, "dur": 4, "args": {"External id": 2}},
        {"name": "fp8_mm", "cat": "kernel", "ts": 12, "dur": 4, "args": {"External id": 3}},
        {"name": "fp8_mm", "cat": "kernel", "ts": 14, "dur": 4, "args": {"External id": 3}},
        {"name": "other", "cat": "kernel", "ts": 22, "dur": 2, "args": {"External id": 99}},
    ]
    result = trace_components(events)
    assert result["text_encode"]["gpu_busy_ms"] == 0.004
    assert result["transformer"]["gpu_busy_ms"] == 0.006
    assert result["other"]["gpu_busy_ms"] == 0.002
    assert result["transformer"]["region_count"] == 1


def test_gpu_user_annotations_are_not_counted_as_cpu_component_regions():
    events = [
        {"name": "QEC/text_encode", "cat": "user_annotation", "pid": 1, "tid": 1, "ts": 0, "dur": 10},
        {"name": "QEC/text_encode", "cat": "gpu_user_annotation", "pid": 0, "tid": 7, "ts": 1, "dur": 7},
    ]
    result = trace_components(events)
    assert result["text_encode"]["region_count"] == 1
    assert result["text_encode"]["cpu_region_duration_sum_ms"] == 0.010
