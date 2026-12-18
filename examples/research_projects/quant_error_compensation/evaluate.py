import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from protocol import (
    assert_comparable,
    digest,
    inspect_fp8_trace,
    scheduler_signature,
    select_cases,
    validate_manifest,
    validate_records,
    write_json,
)
from quality_metrics import score_pair


def stats(values):
    values = np.asarray(values, dtype=float)
    return {
        "n": len(values),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def read_run(path):
    metadata = json.loads((path / "metadata.json").read_text())
    if metadata["status"] != "complete":
        raise ValueError(f"Run is not complete: {path}")
    records = [json.loads(line) for line in (path / "records.jsonl").read_text().splitlines()]
    manifest = json.loads((path / "manifest.json").read_text())
    validate_manifest(manifest)
    if digest(path / "manifest.json") != metadata["manifest_sha256"]:
        raise ValueError("Saved manifest checksum does not match metadata")
    if not metadata.get("source_sha256"):
        raise ValueError("Run lacks experiment source snapshots; rerun with the current runner")
    for name, expected in metadata["source_sha256"].items():
        if digest(path / "source" / name) != expected:
            raise ValueError("Saved experiment source checksum mismatch")
    cases = select_cases(manifest["splits"], metadata["split"], metadata["config"]["seeds"], metadata["limit"])
    validate_records(records, cases, metadata["config"]["repeats"])
    if metadata.get("require_idle_gpu"):
        if metadata["shared_gpu"] or any(
            r.get("gpu_process_count_before") != 1 or r.get("gpu_process_count_after") != 1 for r in records
        ):
            raise ValueError("GPU contention guard observations are missing or not exclusive")
    if metadata["expected_cases"] != len(cases):
        raise ValueError("Expected sample count does not match manifest selection")
    for row in records:
        image = Image.open(path / row["image"]).convert("RGB")
        if image.size != (metadata["config"]["width"], metadata["config"]["height"]):
            raise ValueError("Saved image size differs from run config")
        if hashlib.sha256(image.tobytes()).hexdigest() != row["pixel_sha256"]:
            raise ValueError("Saved image checksum mismatch")
    if metadata.get("group") == "B" and metadata["config"].get("compile"):
        with (path / "fp8_trace.json").open() as f:
            validation = inspect_fp8_trace(json.load(f)["traceEvents"], require_compiled=True)
        metadata["fp8_validation"] = {
            k: validation[k] for k in ("schema_version", "coverage", "compiled_regions", "dtype_evidence_source")
        }
    return metadata, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp16", required=True, type=Path)
    parser.add_argument("--fp8", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    a, records_a = read_run(args.fp16)
    b, records_b = read_run(args.fp8)
    keyed_a = {(r["id"], r["seed"]): r for r in records_a if r["repeat"] == 0}
    keyed_b = {(r["id"], r["seed"]): r for r in records_b if r["repeat"] == 0}
    assert_comparable(a, b, set(keyed_a), set(keyed_b))
    if a["group"] != "A" or b["group"] != "B" or not b.get("fp8_compute_verified"):
        raise ValueError("Expected FP16 A and profiler-verified FP8 B")
    if scheduler_signature(a) != scheduler_signature(b):
        raise ValueError("Scheduler configurations differ")
    if a["environment"]["cuda_visible_devices"] != b["environment"]["cuda_visible_devices"]:
        raise ValueError("A/B must run on the same physical GPU")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "comparisons").mkdir()
    if b.get("fp8_validation"):
        write_json(args.output / "fp8_validation.json", b["fp8_validation"])

    import lpips
    from huggingface_hub import HfApi
    from transformers import CLIPModel, CLIPProcessor

    clip_id = "openai/clip-vit-large-patch14"
    clip_revision = HfApi().model_info(clip_id).sha
    clip = CLIPModel.from_pretrained(clip_id, revision=clip_revision).eval().to(args.device)
    processor = CLIPProcessor.from_pretrained(clip_id, revision=clip_revision)
    perceptual = lpips.LPIPS(net="alex", version="0.1").eval().to(args.device)
    scores = []
    with torch.inference_mode():
        for key in keyed_a:
            ra, rb = keyed_a[key], keyed_b[key]
            if ra["prompt"] != rb["prompt"]:
                raise ValueError("Paired prompt text changed")
            ia = Image.open(args.fp16 / ra["image"]).convert("RGB")
            ib = Image.open(args.fp8 / rb["image"]).convert("RGB")
            if ia.size != ib.size:
                raise ValueError("Paired image resolutions differ")
            metrics = score_pair(clip, processor, perceptual, ia, ib, ra["prompt"], args.device)
            distance = metrics["lpips_fp8_vs_fp16"]
            scores.append(
                {
                    "id": key[0],
                    "seed": key[1],
                    "prompt": ra["prompt"],
                    **metrics,
                }
            )
            thumb_a, thumb_b = ia.copy(), ib.copy()
            thumb_a.thumbnail((512, 512))
            thumb_b.thumbnail((512, 512))
            panel = Image.new("RGB", (1024, 552), "white")
            panel.paste(thumb_a, (0, 40))
            panel.paste(thumb_b, (512, 40))
            draw = ImageDraw.Draw(panel)
            draw.text((10, 8), f"A FP16 | {key[0]} seed={key[1]}", fill="black")
            draw.text((522, 8), f"B FP8 | LPIPS={distance:.4f}", fill="black")
            panel.save(args.output / "comparisons" / f"{key[0]}_seed{key[1]}.png")
            print(f"evaluated {key[0]} seed={key[1]}", flush=True)
    with (args.output / "quality.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    summary = {
        "timing_protocol": {
            "A_cleanup": a.get("pre_measurement_cleanup"),
            "B_cleanup": b.get("pre_measurement_cleanup"),
            "legacy_cleanup_absent": not all("pre_measurement_cleanup" in m for m in (a, b)),
        },
        "fp8_validation": b.get("fp8_validation"),
        "test_fixture_only": a["config"].get("test_fixture_only", False),
        "cases": len(scores),
        "split": a["split"],
        "partial_split": a["limit"] is not None,
        "model_id": a["config"]["model_id"],
        "model_revision": a["config"]["model_revision"],
        "shared_gpu": a["shared_gpu"] or b["shared_gpu"],
        "quality_repeat": 0,
        "metric_definition": {
            "clip": "max(100*cos(CLIP image embedding, CLIP text embedding), 0)",
            "clip_model": clip_id,
            "clip_revision": clip_revision,
            "clip_preprocessing": "CLIPProcessor native resize/crop, text truncation at 77 tokens",
            "truncated_prompts": sum(r["clip_text_truncated"] for r in scores),
            "lpips": "alex v0.1, native resolution RGB [-1,1], paired with FP16 same prompt/seed",
        },
        "A": {},
        "B": {},
    }
    for group, records, column in (("A", records_a, "clipscore_fp16"), ("B", records_b, "clipscore_fp8")):
        summary[group] = {
            "clipscore": stats([r[column] for r in scores]),
            "latency_s": stats([r["latency_s"] for r in records]),
            "peak_allocated_mib": stats([r["peak_allocated_mib"] for r in records]),
            "peak_reserved_mib": stats([r["peak_reserved_mib"] for r in records]),
            "within_case_latency_std_mean_s": float(
                np.mean(
                    [
                        np.std([r["latency_s"] for r in records if (r["id"], r["seed"]) == key], ddof=1)
                        for key in keyed_a
                    ]
                )
            ),
            "repeat_pixel_identity_all_cases": all(
                len({r["pixel_sha256"] for r in records if (r["id"], r["seed"]) == key}) == 1 for key in keyed_a
            ),
        }
    summary["lpips_fp8_vs_fp16"] = stats([r["lpips_fp8_vs_fp16"] for r in scores])
    summary["speedup_fp8"] = summary["A"]["latency_s"]["mean"] / summary["B"]["latency_s"]["mean"]
    summary["speedup_definition"] = (
        "mean(A full-pipeline latency) / mean(B full-pipeline latency) over identical cases and repeat count"
    )
    write_json(args.output / "summary.json", summary)
    with (args.output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "group",
                "clipscore_mean",
                "lpips_mean",
                "latency_mean_s",
                "latency_std_s",
                "latency_p95_s",
                "speedup",
                "peak_allocated_mib",
                "peak_reserved_mib",
            ],
        )
        writer.writeheader()
        for group in ("A", "B"):
            s = summary[group]
            writer.writerow(
                {
                    "group": group,
                    "clipscore_mean": s["clipscore"]["mean"],
                    "lpips_mean": 0.0 if group == "A" else summary["lpips_fp8_vs_fp16"]["mean"],
                    "latency_mean_s": s["latency_s"]["mean"],
                    "latency_std_s": s["latency_s"]["std"],
                    "latency_p95_s": s["latency_s"]["p95"],
                    "speedup": 1.0 if group == "A" else summary["speedup_fp8"],
                    "peak_allocated_mib": s["peak_allocated_mib"]["max"],
                    "peak_reserved_mib": s["peak_reserved_mib"]["max"],
                }
            )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
