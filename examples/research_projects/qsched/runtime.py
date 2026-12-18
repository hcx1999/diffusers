"""Runtime and native CPU-to-CUDA kernel correlation for the SDXL experiment."""

import hashlib
import json
import os

import torch
from backend import gpu_process_ids
from protocol import require_single_gpu_process, write_json
from schedule import QSAncestralScheduler

from diffusers import StableDiffusionXLPipeline


def guard():
    require_single_gpu_process(gpu_process_ids())


def load_pipeline(config, precision, compiled, output):
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

    pipe = StableDiffusionXLPipeline.from_pretrained(
        config["model"],
        revision=config["revision"],
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
        add_watermarker=False,
    ).to("cuda")
    pipe.scheduler = QSAncestralScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        num_train_timesteps=1000,
        prediction_type="epsilon",
        steps_offset=1,
        timestep_spacing="trailing",
    )
    pipe.set_progress_bar_config(disable=True)
    pipe.unet.eval().requires_grad_(False)
    for model in (pipe.text_encoder, pipe.text_encoder_2, pipe.vae):
        model.eval().requires_grad_(False)
    if precision in {"w8a8", "w8a8_transformer_blocks"}:
        recipe = Int8DynamicActivationInt8WeightConfig(set_inductor_config=False)
        if precision == "w8a8_transformer_blocks":
            quantize_(pipe.unet, recipe, filter_fn=transformer_block_linear)
        else:
            quantize_(pipe.unet, recipe)
    if precision == "w4a8":
        from torchao.dtypes import MarlinQQQLayout
        from torchao.quantization import Int8DynamicActivationInt4WeightConfig, MappingType

        quantize_(
            pipe.unet,
            Int8DynamicActivationInt4WeightConfig(
                group_size=-1,
                layout=MarlinQQQLayout(),
                act_mapping_type=MappingType.SYMMETRIC,
                set_inductor_config=False,
            ),
            filter_fn=lambda m, _: isinstance(m, torch.nn.Linear)
            and m.in_features % 128 == 0
            and m.out_features % 128 == 0,
        )
    layers = {
        name: {"shape": list(m.weight.shape), "representation": type(m.weight).__name__}
        for name, m in pipe.unet.named_modules()
        if isinstance(m, torch.nn.Linear)
    }
    write_json(output / f"{precision}_linear_layers.json", layers)
    if precision != "fp16" and all(x["representation"] == "Parameter" for x in layers.values()):
        raise RuntimeError("Quantization changed no linear weights")
    if compiled:
        pipe.unet.compile(mode="default", fullgraph=False)
        actual = pipe.unet._compiled_call_impl.get_compiler_config()
        write_json(output / f"{precision}_inductor.json", actual)
    return pipe


def transformer_block_linear(module, name):
    # Batch-1 timestep and pooled-text projections have one activation row.
    # Leave them FP16 because the CUDA _int_mm backend rejects that shape.
    return isinstance(module, torch.nn.Linear) and "transformer_blocks" in name.split(".")


def image_call(pipe, config, cases, program, callback=None):
    pipe.scheduler.program = program
    steps = len(program.sample)
    return pipe(
        prompt=[c["prompt"] for c in cases],
        generator=[torch.Generator(device="cpu").manual_seed(c["seed"]) for c in cases],
        height=config["size"],
        width=config["size"],
        num_inference_steps=steps,
        guidance_scale=0.0,
        output_type="pil",
        callback_on_step_end=callback,
    ).images


def native_int8_evidence(pipe, config, case, program, output):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        image_call(pipe, config, [case], program)
        torch.cuda.synchronize()
    trace_path = output / "int8_trace.json"
    prof.export_chrome_trace(str(trace_path))
    del prof
    events = json.loads(trace_path.read_text())["traceEvents"]
    kernels = {}
    for event in events:
        if event.get("cat") == "kernel":
            kernels.setdefault(event.get("args", {}).get("External id"), []).append(event["name"])
    matches = []
    for event in events:
        data = event.get("args", {})
        linked = kernels.get(data.get("External id"), []) if data.get("External id") is not None else []
        inputs = data.get("Input type", [])
        if "_int_mm" in event.get("name", "") and len(inputs) >= 2 and inputs[:2] == ["signed char"] * 2 and linked:
            matches.append({"operation": event["name"], "input_dtypes": inputs[:2], "kernels": linked})
    # Depending on CUPTI/PyTorch version, the same dtype can be recorded as Char.
    if not matches:
        for event in events:
            data = event.get("args", {})
            types = data.get("Input type", [])
            external = data.get("External id")
            linked = kernels.get(external, []) if external is not None else []
            if (
                "_int_mm" in event.get("name", "")
                and len(types) >= 2
                and all(t.lower() in {"char", "int8", "signed char", "int8_t"} for t in types[:2])
                and linked
            ):
                matches.append({"operation": event["name"], "input_dtypes": types[:2], "kernels": linked})
    integer_kernels = sorted({name for group in kernels.values() for name in group if "s8" in name and "gemm" in name})
    marlin_kernels = sorted(
        {name for group in kernels.values() for name in group if "marlin" in name.lower() and "qqq" in name.lower()}
    )
    result = {
        "marlin_qqq_kernels": marlin_kernels,
        "int8_operations_linked_to_cuda": len(matches),
        "examples": matches[:8],
        "named_s8_gemm_kernels": integer_kernels,
        "trace_sha256": hashlib.file_digest(trace_path.open("rb"), "sha256").hexdigest(),
        "verified": bool(matches or integer_kernels or marlin_kernels),
    }
    write_json(output / "int8_evidence.json", result)
    if not result["verified"]:
        raise RuntimeError("Trace did not establish integer CUDA GEMM. Inspect retained evidence.")
    return result


def selected_device():
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expose one H100 UUID only")
    return os.environ["CUDA_VISIBLE_DEVICES"]
