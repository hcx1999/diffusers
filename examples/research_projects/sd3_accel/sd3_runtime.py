"""Pinned SD3 pipeline, device checks and instrumentation for paired timing."""

import csv
import json
import math
import os
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from backend import environment, gpu_process_ids
from diagnose import compiler_counters
from huggingface_hub import hf_hub_download
from protocol import GPUContentionError, require_single_gpu_process

from diffusers import FlowMatchEulerDiscreteScheduler, StableDiffusion3Pipeline


def write_json(path, data):
    path = Path(path)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    pending.replace(path)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No observations for {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def local_asset(config, filename):
    return Path(
        hf_hub_download(config["model_id"], filename, revision=config["model_revision"], local_files_only=True)
    )


def load_pipeline(config):
    pipe = StableDiffusion3Pipeline.from_pretrained(
        config["model_id"],
        revision=config["model_revision"],
        local_files_only=True,
        torch_dtype=torch.float16,
    ).to("cuda")
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    for name in ("transformer", "text_encoder", "text_encoder_2", "text_encoder_3", "vae"):
        component = getattr(pipe, name)
        if component is not None:
            component.eval().requires_grad_(False)
    return pipe


def claim_idle_gpu():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible H100")
    visible = os.environ["CUDA_VISIBLE_DEVICES"]
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(visible)

    def pids():
        return sorted(p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle))

    if pids():
        raise GPUContentionError(f"GPU occupied before starting {visible}")

    context = torch.empty((), device="cuda")
    owned = pids()
    require_single_gpu_process(owned)
    if owned != sorted(gpu_process_ids()):
        raise GPUContentionError("NVML and nvidia-smi process inventories differ")

    def guard():
        if pids() != owned:
            raise GPUContentionError(f"GPU contention on {visible}. Expected {owned}, observed {pids()}")

    del context
    return guard, environment()


def generation_kwargs(config, case, **extra):
    return {
        "prompt": case["prompt"],
        "height": config["height"],
        "width": config["width"],
        "max_sequence_length": config["max_sequence_length"],
        "num_inference_steps": config["steps"],
        "guidance_scale": config["guidance_scale"],
        "generator": torch.Generator("cpu").manual_seed(case["seed"]),
        "output_type": "pil",
        **extra,
    }


def summarize(values):
    times = np.asarray(values, dtype=float)
    if times.size == 0 or not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("Expected finite nonnegative observations")
    median = float(np.median(times))
    return {
        "count": int(times.size),
        "mean_ms": float(times.mean()),
        "median_ms": median,
        "p95_ms": float(np.percentile(times, 95)),
        "max_ms": float(times.max()),
        "over_5s": int((times > 5000).sum()),
        "over_3x_median": int((times > 3 * median).sum()),
    }


def compiler_activity(before, after):
    watched = ("stats:unique_graphs", "frames:total", "graph_break_total")
    return {key: after.get(key, 0) - before.get(key, 0) for key in watched if after.get(key, 0) != before.get(key, 0)}


def cutoff_bound(fixed_ms, t1_ms, t2_ms, steps, cfg_steps):
    if not 0 <= cfg_steps <= steps or steps <= 0:
        raise ValueError("CFG evaluations must be in [0, steps]")
    if not all(math.isfinite(v) for v in (fixed_ms, t1_ms, t2_ms)) or fixed_ms < 0 or min(t1_ms, t2_ms) <= 0:
        raise ValueError("Invalid latency observations")
    baseline_ms = fixed_ms + steps * t2_ms
    candidate_ms = fixed_ms + cfg_steps * t2_ms + (steps - cfg_steps) * t1_ms
    return {
        "modeled_baseline_ms": baseline_ms,
        "modeled_pruned_ms": candidate_ms,
        "modeled_speedup": baseline_ms / candidate_ms,
    }


@contextmanager
def component_observation(pipe, spans, batches):
    """Instrument the existing call boundary without adding Python inside the compiled graph."""
    transformer = pipe.transformer
    call_key = "_compiled_call_impl" if transformer._compiled_call_impl is not None else "_call_impl"

    def wrap(component, fn):
        def track(*args, **kwargs):
            if component == "transformer":
                hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                batches.append(int(hidden.shape[0]))
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            value = fn(*args, **kwargs)
            end.record()
            spans[component].append((start, end))
            return value

        return track

    with (
        patch.object(pipe, "encode_prompt", wrap("text_encoder", pipe.encode_prompt)),
        patch.object(transformer, call_key, wrap("transformer", getattr(transformer, call_key))),
        patch.object(pipe.vae, "decode", wrap("vae", pipe.vae.decode)),
    ):
        yield


def profile_components(pipe, config, case, guard, mode):
    rows = []
    for repeat in range(3):
        guard()
        spans, batches = defaultdict(list), []
        before = compiler_counters()
        torch.cuda.synchronize()
        wall = time.perf_counter_ns()
        with component_observation(pipe, spans, batches):
            outer_start, outer_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            outer_start.record()
            pipe(**generation_kwargs(config, case))
            outer_end.record()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter_ns() - wall) / 1e6
        guard()
        components = {
            name: sum(start.elapsed_time(end) for start, end in spans[name])
            for name in ("text_encoder", "transformer", "vae")
        }
        outer_ms = outer_start.elapsed_time(outer_end)
        if batches != [2] * config["steps"]:
            raise RuntimeError(f"Unexpected baseline Transformer batch sequence {batches}")
        compile_delta = compiler_activity(before, compiler_counters())
        for name, value in {
            **components,
            "other_stream_elapsed": max(0.0, outer_ms - sum(components.values())),
            "pipeline_stream_elapsed": outer_ms,
            "pipeline_wall": wall_ms,
        }.items():
            rows.append(
                {
                    "mode": mode,
                    "repeat": repeat,
                    "component": name,
                    "elapsed_ms": value,
                    "clock": "synchronized wall"
                    if name == "pipeline_wall"
                    else "CUDA stream events, includes interval gaps",
                    "case": case["id"],
                    "transformer_calls": len(batches),
                    "conditional_evaluations": len(batches),
                    "unconditional_evaluations": batches.count(2),
                    "compile_delta": json.dumps(compile_delta),
                }
            )
    return rows
