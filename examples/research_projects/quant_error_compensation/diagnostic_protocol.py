import math
import statistics


def select_tail_replay(records, threshold=5.0):
    slow = [i for i, row in enumerate(records) if row["latency_s"] > threshold]
    if not slow:
        return []
    chosen = set(slow)
    for i in (slow[0] - 1, slow[-1] + 1):
        if 0 <= i < len(records) and records[i]["latency_s"] <= threshold:
            chosen.add(i)
    return [
        {**records[i], "source_record_index": i, "kind": "historical_slow" if i in slow else "control"}
        for i in sorted(chosen)
    ]


def batch_statistics(seconds, batch_size):
    if batch_size <= 0 or not seconds or any(not math.isfinite(x) or x <= 0 for x in seconds):
        raise ValueError("Positive finite timings and batch size are required")
    values = sorted(seconds)
    mean = statistics.mean(values)
    p95 = values[min(len(values) - 1, math.ceil(0.95 * len(values)) - 1)]
    return {
        "n": len(values),
        "batch_size": batch_size,
        "batch_latency_mean_s": mean,
        "batch_latency_std_s": statistics.stdev(values) if len(values) > 1 else 0.0,
        "batch_latency_median_s": statistics.median(values),
        "batch_latency_p95_s": p95,
        "min_s": values[0],
        "max_s": values[-1],
        "amortized_s_per_image": mean / batch_size,
        "images_per_second": batch_size / mean,
    }


def _union_us(events):
    spans = sorted((e["ts"], e["ts"] + e["dur"]) for e in events)
    total, end = 0.0, float("-inf")
    for start, stop in spans:
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def trace_components(events):
    regions = []
    for event in events:
        name = event.get("name", "")
        category = (
            "transformer"
            if "Torch-Compiled Region" in name
            else "text_encode"
            if name == "QEC/text_encode"
            else "vae_decode"
            if name == "QEC/vae_decode"
            else None
        )
        if category and "dur" in event and event.get("cat") in ("cpu_op", "user_annotation"):
            regions.append((category, event))
    id_category, gemm_ids = {}, set()
    for event in events:
        external_id = event.get("args", {}).get("External id")
        if external_id is None or event.get("cat") == "kernel" or "dur" not in event:
            continue
        if event.get("name", "").startswith(("aten::mm", "aten::addmm", "aten::_scaled_mm")):
            gemm_ids.add(external_id)
        for category, region in regions:
            if (event.get("pid"), event.get("tid")) != (region.get("pid"), region.get("tid")):
                continue
            if (
                region["ts"] - 0.001 <= event["ts"]
                and event["ts"] + event["dur"] <= region["ts"] + region["dur"] + 0.001
            ):
                id_category[external_id] = category
                break
    kernels = [e for e in events if e.get("cat") == "kernel"]
    result = {}
    for category in ("text_encode", "transformer", "vae_decode", "other"):
        subset = [e for e in kernels if id_category.get(e.get("args", {}).get("External id"), "other") == category]
        region_subset = [e for c, e in regions if c == category]
        gemms = [e for e in subset if e.get("args", {}).get("External id") in gemm_ids]
        quant_named = [e for e in subset if any(s in e["name"].lower() for s in ("amax", "clamp", "to_copy", "quant"))]
        result[category] = {
            "kernel_count": len(subset),
            "gpu_busy_ms": _union_us(subset) / 1000,
            "kernel_duration_sum_ms": sum(e["dur"] for e in subset) / 1000,
            "observed_aten_gemm_gpu_busy_ms": _union_us(gemms) / 1000,
            "quantization_named_fused_kernel_busy_ms": _union_us(quant_named) / 1000,
            "region_count": len(region_subset),
            "cpu_region_duration_sum_ms": sum(e["dur"] for e in region_subset) / 1000,
        }
    result["notes"] = {
        "gpu_busy": "Union of actual kernel intervals, attributed by External id and CPU range containment; excludes device idle gaps and memcpy.",
        "gemm": "Only kernels directly linked to observable aten mm/addmm/scaled_mm; not a claim that all fused GEMMs are visible.",
        "quantization_names": "Name-based diagnostic only; fused kernels may also contain normalization/activations, so this is not pure quantization cost.",
    }
    return result
