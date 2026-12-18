import argparse
import gc
import hashlib
import json
import os
import resource
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
from backend import environment, gpu_process_ids, load_pipeline
from diagnostic_protocol import batch_statistics, select_tail_replay, trace_components
from protocol import (
    GPUContentionError,
    digest,
    inspect_fp8_trace,
    require_single_gpu_process,
    validate_config,
    validate_manifest,
    write_json,
)


def compiler_counters():
    from torch._dynamo.utils import counters

    result = {
        f"{category}:{key}": int(value)
        for category in ("stats", "frames", "inductor")
        for key, value in counters[category].items()
        if isinstance(value, int)
    }
    result["graph_break_total"] = sum(counters["graph_break"].values())
    return result


class Measurements:
    def __init__(self, output):
        self.output = output
        self.rows = []
        self.phase = "loading"
        self.stop = threading.Event()
        telemetry_fd, telemetry_name = tempfile.mkstemp(prefix="qec-gpu-", suffix=".jsonl")
        os.close(telemetry_fd)
        self.telemetry_path = Path(telemetry_name)
        self.thread = threading.Thread(target=self.telemetry, daemon=True)

    def telemetry(self):
        fields = ["utilization.gpu", "clocks.sm", "clocks.mem", "power.draw", "temperature.gpu", "memory.used"]
        with self.telemetry_path.open("w") as f:
            while not self.stop.is_set():
                row = {
                    "monotonic_s": time.perf_counter(),
                    "utc": datetime.now(timezone.utc).isoformat(),
                    "phase": self.phase,
                }
                try:
                    value = subprocess.check_output(
                        [
                            "nvidia-smi",
                            f"--id={os.environ['CUDA_VISIBLE_DEVICES']}",
                            f"--query-gpu={','.join(fields)}",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=3,
                    )
                    row["gpu"] = dict(zip(fields, [v.strip() for v in value.strip().split(",")]))
                    row["compute_pids"] = subprocess.check_output(
                        [
                            "nvidia-smi",
                            f"--id={os.environ['CUDA_VISIBLE_DEVICES']}",
                            "--query-compute-apps=pid",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=3,
                    ).split()
                except Exception as error:
                    row["error"] = str(error)
                f.write(json.dumps(row) + "\n")
                f.flush()
                self.stop.wait(1.0)

    def warm(self, fn, label, count=2):
        self.phase = "warmup/" + label
        before_pids = gpu_process_ids()
        require_single_gpu_process(before_pids)
        start = time.perf_counter()
        for _ in range(count):
            fn()
        torch.cuda.synchronize()
        collected = gc.collect()
        print(f"warmup {label}: {time.perf_counter() - start:.3f}s excluded, gc={collected}", flush=True)

    def call(self, fn, label, batch_size=1, details=None):
        self.phase = label
        before_pids = gpu_process_ids()
        require_single_gpu_process(before_pids)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = compiler_counters()
        usage_before = resource.getrusage(resource.RUSAGE_SELF)
        gc_state = {"count": 0, "seconds": 0.0, "start": None}

        def observe_gc(phase, info):
            if phase == "start":
                gc_state["start"] = time.perf_counter()
            elif gc_state["start"] is not None:
                gc_state["count"] += 1
                gc_state["seconds"] += time.perf_counter() - gc_state["start"]
                gc_state["start"] = None

        start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        gc.callbacks.append(observe_gc)
        start_event.record()
        start = time.perf_counter()
        cpu_start = time.process_time()
        try:
            value = fn()
            end_event.record()
            torch.cuda.synchronize()
            wall = time.perf_counter() - start
            cpu = time.process_time() - cpu_start
        finally:
            gc.callbacks.remove(observe_gc)
        after = compiler_counters()
        usage_after = resource.getrusage(resource.RUSAGE_SELF)
        row = {
            "label": label,
            "batch_size": batch_size,
            "wall_s": wall,
            "cpu_process_s": cpu,
            "cuda_stream_span_ms": start_event.elapsed_time(end_event),
            "start_monotonic_s": start,
            "end_monotonic_s": start + wall,
            "gc_collections": gc_state["count"],
            "gc_seconds": gc_state["seconds"],
            "minor_faults": usage_after.ru_minflt - usage_before.ru_minflt,
            "major_faults": usage_after.ru_majflt - usage_before.ru_majflt,
            "involuntary_context_switches": usage_after.ru_nivcsw - usage_before.ru_nivcsw,
            "voluntary_context_switches": usage_after.ru_nvcsw - usage_before.ru_nvcsw,
            "compiler_delta": {
                key: after.get(key, 0) - before.get(key, 0) for key in after if after.get(key, 0) != before.get(key, 0)
            },
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "details": details,
        }
        after_pids = gpu_process_ids()
        require_single_gpu_process(after_pids)
        row["gpu_process_count_before"] = len(before_pids)
        row["gpu_process_count_after"] = len(after_pids)
        if hasattr(value, "images") and isinstance(value.images, list):
            row["first_image_pixel_sha256"] = hashlib.sha256(value.images[0].tobytes()).hexdigest()
        self.rows.append(row)
        with (self.output / "measurements.jsonl").open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"{label}: wall={wall:.6f}s cpu={cpu:.4f}s gc={gc_state['seconds']:.6f}s compiler_delta={row['compiler_delta']}",
            flush=True,
        )
        return value

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=7)
        shutil.copy2(self.telemetry_path, self.output / "gpu_telemetry.jsonl")
        self.telemetry_path.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["A", "B"], required=True)
    parser.add_argument("--config", default="data/sd3_compile.resolved.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--formal-run", default="outputs/sd3_formal_guarded_compile_20261116_attempt1", type=Path)
    args = parser.parse_args()
    c = json.loads(Path(args.config).read_text())
    validate_config(c)
    if c["family"] != "sd3" or not c["compile"]:
        raise ValueError("This diagnostic expects the compiled SD3 baseline config")
    manifest = json.loads(Path("data/parti_manifest.json").read_text())
    validate_manifest(manifest)
    fixed = manifest["splits"]["calibration"][:4]
    old = [json.loads(line) for line in (args.formal_run / "B/records.jsonl").read_text().splitlines()]
    replay = select_tail_replay(old)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "source").mkdir()
    for name in (
        "diagnose.py",
        "diagnostic_protocol.py",
        "backend.py",
        "protocol.py",
        "env.sh",
        "environment.lock.txt",
        "toolchain.lock.txt",
    ):
        shutil.copy2(name, args.output / "source" / name)
    metadata = {
        "status": "started",
        "group": args.group,
        "config": c,
        "environment": environment(),
        "calibration_cases": fixed,
        "tail_replay": replay,
        "formal_records_sha256": digest(args.formal_run / "B/records.jsonl"),
        "definitions": {
            "cuda_stream_span": "Includes device idle gaps, not pure kernel busy time",
            "components": "Separate synchronized probes; do not add them as an exact decomposition of an ordinary call",
            "profiling": "Separate untimed pass, after all timing probes",
        },
    }
    write_json(args.output / "metadata.json", metadata)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    measure = Measurements(args.output)
    try:
        pipe, inventory = load_pipeline(c, args.group)
        require_single_gpu_process(gpu_process_ids())
        write_json(args.output / "linear_inventory.json", inventory)
        measure.thread.start()

        def kwargs(cases, seed_override=None):
            seeds = seed_override or [42 + i for i in range(len(cases))]
            return {
                "prompt": [r["prompt"] for r in cases],
                "height": c["height"],
                "width": c["width"],
                "num_inference_steps": c["steps"],
                "guidance_scale": c["guidance_scale"],
                "max_sequence_length": c["max_sequence_length"],
                "output_type": "pil",
                "generator": [torch.Generator(device="cpu").manual_seed(seed) for seed in seeds],
            }

        with torch.no_grad():
            for batch in (1, 2, 4):
                cases = fixed[:batch]

                def fn():
                    return pipe(**kwargs(cases))

                measure.warm(fn, f"e2e_bs{batch}")
                for repeat in range(3):
                    value = measure.call(fn, f"e2e_bs{batch}", batch, {"repeat": repeat})
                    if repeat == 0:
                        value.images[0].save(args.output / f"batch{batch}_first_image.png")
                    del value

            def encode():
                return pipe.encode_prompt(
                    [fixed[0]["prompt"]],
                    None,
                    None,
                    device=torch.device("cuda"),
                    do_classifier_free_guidance=True,
                    max_sequence_length=c["max_sequence_length"],
                )

            measure.warm(encode, "text_encode")
            for repeat in range(3):
                embeddings = measure.call(encode, "text_encode", details={"repeat": repeat})
            embedding_kwargs = dict(
                zip(
                    (
                        "prompt_embeds",
                        "negative_prompt_embeds",
                        "pooled_prompt_embeds",
                        "negative_pooled_prompt_embeds",
                    ),
                    embeddings,
                )
            )

            def denoise():
                params = kwargs(fixed[:1])
                params.pop("prompt")
                params.update(embedding_kwargs)
                params["output_type"] = "latent"
                return pipe(**params)

            measure.warm(denoise, "cached_embedding_denoise_loop")
            for repeat in range(3):
                latent_output = measure.call(denoise, "cached_embedding_denoise_loop", details={"repeat": repeat})
            decode_input = latent_output.images / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor

            def decode():
                return pipe.vae.decode(decode_input, return_dict=False)

            measure.warm(decode, "vae_decode")
            for repeat in range(3):
                measure.call(decode, "vae_decode", details={"repeat": repeat})

            measure.warm(lambda: pipe(**kwargs(fixed[:1])), "tail_replay_bs1")
            for case in replay:
                value = measure.call(lambda: pipe(**kwargs([case], [case["seed"]])), "tail_replay", details=case)
                del value

            measure.warm(lambda: pipe(**kwargs(fixed[:1])), "native_profile", count=1)
            measure.phase = "native_profile"
            from torch.profiler import ProfilerActivity, profile, record_function

            original_encode, original_decode = pipe.encode_prompt, pipe.vae.decode

            def annotated_encode(*a, **kw):
                with record_function("QEC/text_encode"):
                    return original_encode(*a, **kw)

            def annotated_decode(*a, **kw):
                with record_function("QEC/vae_decode"):
                    return original_decode(*a, **kw)

            pipe.encode_prompt, pipe.vae.decode = annotated_encode, annotated_decode
            before_profile = compiler_counters()
            try:
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
                    pipe(**kwargs(fixed[:1]))
                    torch.cuda.synchronize()
            finally:
                pipe.encode_prompt, pipe.vae.decode = original_encode, original_decode
            require_single_gpu_process(gpu_process_ids())
            prof.export_chrome_trace(str(args.output / "component_trace.json"))
            with (args.output / "component_trace.json").open() as f:
                events = json.load(f)["traceEvents"]
            write_json(args.output / "component_profile.json", trace_components(events))
            if args.group == "B":
                write_json(args.output / "fp8_evidence.json", inspect_fp8_trace(events, require_compiled=c["compile"]))
            after_profile = compiler_counters()
            metadata["profile_compiler_delta"] = {
                key: after_profile.get(key, 0) - before_profile.get(key, 0)
                for key in after_profile
                if after_profile.get(key, 0) != before_profile.get(key, 0)
            }
        summaries = {}
        for label in sorted({r["label"] for r in measure.rows}):
            subset = [r for r in measure.rows if r["label"] == label]
            summaries[label] = batch_statistics([r["wall_s"] for r in subset], subset[0]["batch_size"])
        write_json(args.output / "summary.json", summaries)
        write_json(args.output / "all_measurements.json", measure.rows)
        metadata["status"] = "complete"
        metadata["environment_after"] = environment()
    except Exception:
        metadata["status"] = "failed"
        metadata["error"] = traceback.format_exc()
        raise
    finally:
        measure.close()
        write_json(args.output / "metadata.json", metadata)


if __name__ == "__main__":
    try:
        main()
    except GPUContentionError:
        raise SystemExit(75)
