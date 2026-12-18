import hashlib
import json
import random
from pathlib import Path


class GPUContentionError(RuntimeError):
    pass


def require_single_gpu_process(pids):
    if len(pids) != 1:
        raise GPUContentionError(
            f"Expected only this inference process on the selected GPU; observed {len(pids)} processes"
        )


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def make_splits(rows, seed):
    unique = {}
    for i, row in enumerate(rows):
        text = row["Prompt"].strip()
        if text and text not in unique:
            unique[text] = {"id": f"parti_{i:04d}", "prompt": text, "category": row.get("Category", "")}
    records = list(unique.values())
    random.Random(seed).shuffle(records)
    sizes = {"calibration": 100, "debug": 20, "initial": 50, "formal": 200}
    if len(records) < sum(sizes.values()):
        raise ValueError("At least 370 unique PartiPrompts are required")
    result, start = {}, 0
    for split, size in sizes.items():
        result[split] = records[start : start + size]
        start += size
    return result


def validate_manifest(manifest):
    if manifest["dataset_id"] != "nateraw/parti-prompts" or not manifest.get("revision"):
        raise ValueError("Expected a versioned PartiPrompts manifest")
    texts, ids = set(), set()
    for name, count in {"calibration": 100, "debug": 20, "initial": 50, "formal": 200}.items():
        rows = manifest["splits"][name]
        if len(rows) != count:
            raise ValueError(f"{name} requires exactly {count} prompts")
        for row in rows:
            text = row["prompt"].strip()
            if not text or text in texts or row["id"] in ids:
                raise ValueError("Prompt text and IDs must be unique across all splits")
            texts.add(text)
            ids.add(row["id"])


def select_cases(splits, split, seeds, limit=None):
    if split not in ("debug", "initial", "formal"):
        raise ValueError("Calibration prompts cannot be used for evaluation")
    rows = splits[split]
    if limit is not None:
        if limit <= 0 or limit > len(rows):
            raise ValueError("limit must be positive and no larger than the split")
        rows = rows[:limit]
    chosen_seeds = seeds if split == "formal" else seeds[:1]
    return [{**row, "seed": seed} for row in rows for seed in chosen_seeds]


def validate_config(c):
    if c["family"] not in ("sd3", "sdxl"):
        raise ValueError("family must be sd3 or sdxl")
    for field in ("height", "width"):
        if c[field] <= 0 or c[field] % 64:
            raise ValueError(f"{field} must be a positive multiple of 64")
    if c["steps"] < 1 or c["warmup"] < 1 or c["repeats"] < 2:
        raise ValueError("steps/warmup must be positive and repeats must be >= 2")
    if len(c["seeds"]) != 2 or len(set(c["seeds"])) != 2:
        raise ValueError("Specify exactly two distinct seeds for formal evaluation")
    if not c.get("model_revision"):
        raise ValueError("Resolve a fixed model_revision before running")


def assert_comparable(a, b, keys_a, keys_b):
    for field in ("config", "manifest_sha256", "split", "limit"):
        if a[field] != b[field]:
            raise ValueError(f"A/B settings differ: {field}")
    for field in ("versions", "git_sha", "torch_cuda", "cuda_visible_devices", "gpu_uuid", "compiler", "thread_env"):
        if a.get("environment", {}).get(field) != b.get("environment", {}).get(field):
            raise ValueError(f"A/B environment differs: {field}")
    if a.get("source_sha256") != b.get("source_sha256"):
        raise ValueError("A/B experiment source differs")
    if a.get("require_idle_gpu", False) != b.get("require_idle_gpu", False):
        raise ValueError("A/B GPU contention policies differ")
    if not keys_a or keys_a != keys_b:
        raise ValueError("Incomplete paired prompt/seed results")


def reserved_method(group):
    if group in ("C", "D"):
        raise NotImplementedError(f"Group {group}: compensation method has not been defined")
    if group not in ("A", "B"):
        raise ValueError(f"Unknown group: {group}")


def validate_records(records, cases, repeats):
    expected = {(c["id"], c["seed"], r): c["prompt"] for c in cases for r in range(repeats)}
    found = {}
    for row in records:
        key = (row["id"], row["seed"], row["repeat"])
        if key in found:
            raise ValueError("Duplicate prompt/seed/repeat result")
        found[key] = row["prompt"]
        if row["latency_s"] <= 0:
            raise ValueError("Latency must be positive")
    if found != expected:
        raise ValueError("Incomplete or changed prompt/seed/repeat records")


def scheduler_signature(metadata):
    return metadata["scheduler_class"], {k: v for k, v in metadata["scheduler"].items() if not k.startswith("_")}


def trace_fp8_operands(events):
    operands = []
    for event in events:
        if event.get("name") != "aten::_scaled_mm":
            continue
        types = event.get("args", {}).get("Input type", [])
        shapes = event.get("args", {}).get("Input Dims", [])
        if len(types) < 2 or types[:2] != ["c10::Float8_e4m3fn"] * 2 or len(shapes) < 2:
            raise ValueError("Native profiler did not establish E4M3 operands for scaled_mm")
        operands.append({"a_dtype": types[0], "b_dtype": types[1], "a_shape": shapes[0], "b_shape": shapes[1]})
    if not operands:
        raise ValueError("No FP8 scaled_mm operations in native profiler trace")
    return operands


def inspect_fp8_trace(events, require_compiled=False):
    operands = trace_fp8_operands(events)
    matrix_events = [e for e in events if e.get("name") == "aten::_scaled_mm"]
    regions = [e for e in events if "Torch-Compiled Region" in e.get("name", "")]
    kernels = {}
    for event in events:
        if event.get("cat") == "kernel":
            args = event.get("args", {})
            kernels.setdefault(args.get("External id"), []).append(event)
    scaled, covered, names = [], 0, set()
    for event, operand in zip(matrix_events, operands):
        external_id = event.get("args", {}).get("External id")
        linked = kernels.get(external_id, []) if external_id is not None else []
        if not linked:
            raise ValueError("FP8 scaled_mm has no directly correlated CUDA compute kernel")
        inside = any(
            event.get("pid") == region.get("pid")
            and event.get("tid") == region.get("tid")
            and region["ts"] <= event["ts"]
            and event["ts"] + event["dur"] <= region["ts"] + region["dur"]
            for region in regions
        )
        covered += int(inside)
        if require_compiled and not inside:
            raise ValueError("FP8 scaled_mm lies outside the compiled regions")
        linked_names = sorted({k["name"] for k in linked})
        names.update(linked_names)
        operand["cuda_devices"] = sorted({k["args"]["device"] for k in linked})
        operand["external_id"] = external_id
        operand["inside_compiled_region"] = inside
        scaled.append(
            {
                "name": event["name"],
                "external_id": external_id,
                "shapes": event["args"]["Input Dims"],
                "cuda_kernels": linked_names,
            }
        )
    return {
        "schema_version": 2,
        "scaled_mm_operands": operands,
        "scaled_mm_ops": scaled,
        "compiled_regions": len(regions),
        "fp8_cuda_kernels": sorted(names),
        "coverage": {"scaled_mm": len(operands), "with_cuda_kernel": len(scaled), "inside_compiled_region": covered},
        "dtype_evidence_source": "native profiler Input type; correlated by External id; no TorchDispatchMode",
    }
