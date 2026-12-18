import argparse
import gc
import json
import shutil
import time
import traceback
from pathlib import Path

import torch
from backend import call_kwargs, environment, gpu_process_ids, load_pipeline, profile_fp8
from diagnose import Measurements
from diagnostic_protocol import batch_statistics
from protocol import GPUContentionError, require_single_gpu_process, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["A", "B"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    c = json.loads(Path("data/sd3_compile.resolved.json").read_text())
    case = {**json.loads(Path("data/parti_manifest.json").read_text())["splits"]["calibration"][0], "seed": 42}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "source").mkdir()
    for name in ("profile_control.py", "diagnose.py", "diagnostic_protocol.py", "backend.py", "protocol.py", "env.sh"):
        shutil.copy2(name, args.output / "source" / name)
    metadata = {"status": "started", "group": args.group, "config": c, "case": case, "environment": environment()}
    write_json(args.output / "metadata.json", metadata)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    measure = Measurements(args.output)
    try:
        pipe, _ = load_pipeline(c, args.group)
        require_single_gpu_process(gpu_process_ids())
        measure.thread.start()

        def fn():
            return pipe(**call_kwargs(c, case))

        with torch.no_grad():
            measure.warm(fn, "profile_control")
            for repeat in range(3):
                measure.call(fn, "before_profile", details={"repeat": repeat})
            measure.phase = "native_profile_control"
            if args.group == "B":
                profile_fp8(fn, args.output, expect_compiled=True)
            else:
                from torch.profiler import ProfilerActivity, profile

                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
                    fn()
                    torch.cuda.synchronize()
                prof.export_chrome_trace(str(args.output / "fp16_trace.json"))
                del prof
            start = time.perf_counter()
            collected = gc.collect()
            torch.cuda.synchronize()
            metadata["profile_cleanup"] = {"objects": collected, "seconds_excluded": time.perf_counter() - start}
            for repeat in range(3):
                measure.call(fn, "after_profile", details={"repeat": repeat})
        write_json(
            args.output / "summary.json",
            {
                label: batch_statistics([r["wall_s"] for r in measure.rows if r["label"] == label], 1)
                for label in ("before_profile", "after_profile")
            },
        )
        write_json(args.output / "all_measurements.json", measure.rows)
        metadata["status"] = "complete"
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
