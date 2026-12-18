import importlib.metadata
import json
import os
import subprocess

import torch
from protocol import inspect_fp8_trace, reserved_method, write_json


def gpu_process_ids():
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    output = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id=GPU-{uuid}",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return [int(line.strip()) for line in output.splitlines() if line.strip()]


def environment():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU using CUDA_VISIBLE_DEVICES=<GPU UUID>")
    props = torch.cuda.get_device_properties(0)
    return {
        "gpu": props.name,
        "gpu_uuid": str(props.uuid),
        "capability": list(torch.cuda.get_device_capability(0)),
        "total_memory_bytes": props.total_memory,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_cuda": torch.version.cuda,
        "compiler": {
            key: {
                "path": os.environ[key],
                "version": subprocess.check_output([os.environ[key], "-dumpfullversion"], text=True).strip(),
            }
            for key in ("CC", "CXX")
            if os.environ.get(key)
        },
        "thread_env": {
            key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS")
        },
        "versions": {
            p: importlib.metadata.version(p)
            for p in (
                "torch",
                "torchvision",
                "torchao",
                "diffusers",
                "transformers",
                "accelerate",
                "lpips",
                "torchmetrics",
            )
        },
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "nvidia_smi": subprocess.check_output(["nvidia-smi"], text=True),
    }


def quantization_config():
    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig
    from torchao.quantization.granularity import PerTensor

    from diffusers import TorchAoConfig

    if torch.cuda.get_device_capability(0) < (8, 9):
        raise RuntimeError("This FP8 backend requires SM89+; no simulated fallback is allowed")
    return TorchAoConfig(
        Float8DynamicActivationFloat8WeightConfig(
            granularity=PerTensor(),
            version=2,
            set_inductor_config=False,
        )
    )


def load_pipeline(c, group):
    reserved_method(group)
    from diffusers import (
        EulerDiscreteScheduler,
        FlowMatchEulerDiscreteScheduler,
        SD3Transformer2DModel,
        StableDiffusion3Pipeline,
        StableDiffusionXLPipeline,
        UNet2DConditionModel,
    )

    sd3 = c["family"] == "sd3"
    cls = StableDiffusion3Pipeline if sd3 else StableDiffusionXLPipeline
    component = "transformer" if sd3 else "unet"
    kwargs = {"torch_dtype": torch.float16, "revision": c["model_revision"]}
    if group == "B":
        model_cls = SD3Transformer2DModel if sd3 else UNet2DConditionModel
        kwargs[component] = model_cls.from_pretrained(
            c["model_id"],
            subfolder=component,
            revision=c["model_revision"],
            torch_dtype=torch.float16,
            device_map="cuda",
            quantization_config=quantization_config(),
        )
    pipe = cls.from_pretrained(c["model_id"], **kwargs).to("cuda")
    scheduler_cls = FlowMatchEulerDiscreteScheduler if sd3 else EulerDiscreteScheduler
    pipe.scheduler = scheduler_cls.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    denoiser = getattr(pipe, component)
    inventory = []
    for name, module in denoiser.named_modules():
        if isinstance(module, torch.nn.Linear):
            w = module.weight
            inventory.append(
                {
                    "name": name,
                    "shape": list(w.shape),
                    "dtype": str(w.dtype),
                    "type": type(w).__module__ + "." + type(w).__name__,
                    "fp8_storage_dtype": str(w.qdata.dtype) if hasattr(w, "qdata") else None,
                }
            )
    if group == "B" and not any(r["fp8_storage_dtype"] == "torch.float8_e4m3fn" for r in inventory):
        raise RuntimeError("No FP8 storage found after official quantized loading")
    if c["compile"]:
        denoiser.compile(mode="default", fullgraph=False)
    return pipe, inventory


def call_kwargs(c, case):
    kwargs = {
        "prompt": case["prompt"],
        "height": c["height"],
        "width": c["width"],
        "num_inference_steps": c["steps"],
        "guidance_scale": c["guidance_scale"],
        "generator": torch.Generator(device="cpu").manual_seed(case["seed"]),
        "num_images_per_prompt": 1,
        "output_type": "pil",
    }
    if c["family"] == "sd3":
        kwargs["max_sequence_length"] = c["max_sequence_length"]
    return kwargs


def profile_fp8(fn, output_dir, expect_compiled=False):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        fn()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(output_dir / "fp8_trace.json"))
    with (output_dir / "fp8_trace.json").open() as f:
        trace = json.load(f)
    result = inspect_fp8_trace(trace["traceEvents"], require_compiled=expect_compiled)
    write_json(output_dir / "fp8_evidence.json", result)
    return result
