import hashlib
import inspect
import json
import math
import statistics
import time
import traceback
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch


class ProbeDeadline(TimeoutError):
    pass


def _check(guard, deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise ProbeDeadline("SD3 probe deadline reached")
    if guard is not None:
        guard()


def _counters():
    from torch._dynamo.utils import counters

    return {
        f"{group}:{name}": int(value)
        for group, entries in counters.items()
        for name, value in entries.items()
        if isinstance(value, int)
    }


def _delta(before, after):
    return {
        key: after.get(key, 0) - before.get(key, 0)
        for key in before.keys() | after.keys()
        if after.get(key, 0) != before.get(key, 0)
    }


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _image_digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def _stats(seconds, batch, cuda_ms=None):
    if not seconds or batch <= 0 or any(not math.isfinite(x) or x <= 0 for x in seconds):
        raise ValueError("positive finite samples and batch required")
    mean = statistics.mean(seconds)
    result = {
        "n": len(seconds),
        "transformer_batch": batch,
        "forward_mean_s": mean,
        "forward_median_s": statistics.median(seconds),
        "forward_min_s": min(seconds),
        "forward_max_s": max(seconds),
        "forward_p95_s": sorted(seconds)[math.ceil(0.95 * len(seconds)) - 1],
        "p95_definition": "nearest-rank descriptive sample quantile",
        "amortized_s_per_sample": mean / batch,
        "samples_per_second": batch / mean,
    }
    if cuda_ms is not None:
        if len(cuda_ms) != len(seconds) or any(not math.isfinite(x) or x <= 0 for x in cuda_ms):
            raise ValueError("CUDA samples must be positive, finite and match wall samples")
        result["cuda_mean_ms"] = statistics.mean(cuda_ms)
        result["cuda_median_ms"] = statistics.median(cuda_ms)
        result["cuda_scope"] = "CUDA stream interval includes idle gaps; not kernel busy time"
    return result


def _registry_hooks(transformer):
    return {
        name: list(module._diffusers_hook.hooks)
        for name, module in transformer.named_modules()
        if hasattr(module, "_diffusers_hook")
    }


def _reset(transformer):
    registry = getattr(transformer, "_diffusers_hook", None)
    if registry is not None:
        registry.reset_stateful_hooks(recurse=True)
    else:
        for module in transformer.modules():
            child = getattr(module, "_diffusers_hook", None)
            if child is not None:
                child.reset_stateful_hooks(recurse=False)


@contextmanager
def _isolated_hooks(transformer):
    before = _registry_hooks(transformer)
    try:
        yield
    finally:
        _reset(transformer)
        for name, module in transformer.named_modules():
            registry = getattr(module, "_diffusers_hook", None)
            if registry is not None:
                for hook in reversed(list(registry.hooks)):
                    if hook not in before.get(name, []):
                        registry.remove_hook(hook, recurse=False)
                registry.invalidate_child_registries_cache()
        if _registry_hooks(transformer) != {
            **before,
            **{key: [] for key in _registry_hooks(transformer) if key not in before},
        }:
            raise RuntimeError("Probe hook cleanup did not restore original hooks")


@contextmanager
def _count_compute(transformer):
    counts = Counter()
    handles = []

    def counter(name):
        def count(module, args):
            counts[name] += 1
            if name.startswith("actual_") and args and torch.is_tensor(args[0]):
                counts[f"observed_bs{args[0].shape[0]}.{name}"] += 1

        return count

    for i, block in enumerate(transformer.transformer_blocks):
        handles.append(block.register_forward_pre_hook(counter(f"block_invocations.{i}")))
        if hasattr(block, "ff"):
            handles.append(block.ff.register_forward_pre_hook(counter(f"actual_ff.{i}")))
        if hasattr(block, "attn") and hasattr(block.attn, "to_q"):
            handles.append(block.attn.to_q.register_forward_pre_hook(counter(f"actual_attention_q.{i}")))
    try:
        yield counts
    finally:
        for handle in handles:
            handle.remove()


def static_compatibility(pipe):
    from diffusers.callbacks import SD3CFGCutoffCallback
    from diffusers.hooks import FasterCacheConfig, FirstBlockCacheConfig, TaylorSeerCacheConfig
    from diffusers.hooks.first_block_cache import FBCBlockHook
    from diffusers.hooks.hooks import StateManager

    transformer = pipe.transformer
    blocks = list(transformer.transformer_blocks)
    has_context = hasattr(transformer, "cache_context") and "cache_context" in inspect.getsource(type(pipe).__call__)
    tail_none = bool(blocks and getattr(blocks[-1], "context_pre_only", False))
    fbc_source = inspect.getsource(FBCBlockHook.new_forward)
    return {
        "transformer_class": type(transformer).__name__,
        "block_class": type(blocks[0]).__name__ if blocks else None,
        "num_blocks": len(blocks),
        "cache_mixin_api": hasattr(transformer, "enable_cache"),
        "pipeline_cache_context": has_context,
        "state_manager_requires_context": "self.context.name" in inspect.getsource(StateManager.get_state),
        "cfg_cutoff": {
            "api": SD3CFGCutoffCallback.__name__,
            "batch_limit": 1,
            "cutoff_step_ratio": 0.5,
            "reason": "Official callback slices embeddings with [-1:]; pipeline probes use one prompt per call.",
        },
        "first_block_cache": {
            "api": FirstBlockCacheConfig.__name__,
            "threshold": 0.05,
            "sd3_tail_returns_none_context": tail_none,
            "tail_hook_subtracts_context": "return_encoder_hidden_states_index] -" in fbc_source,
            "context_integration_present": has_context,
        },
        "taylorseer": {
            "api": TaylorSeerCacheConfig.__name__,
            "cache_interval": 3,
            "disable_cache_before_step": 3,
            "taylor_factors_dtype": "torch.float16",
            "context_integration_present": has_context,
        },
        "faster_cache": {
            "api": FasterCacheConfig.__name__,
            "tensor_format": "BCHW",
            "spatial_attention_block_identifiers": [r"^transformer_blocks\.[0-9]+\.attn$"],
            "additional_cfg_split_input": "pooled_projections",
            "reason": "SD3 top-level input/output is BCHW; joint-attention tuple is supported by the official hook.",
        },
    }


def _measure(fn, label, out, guard, deadline):
    _check(guard, deadline)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = _counters()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    start = time.monotonic()
    result = fn()
    end.record()
    torch.cuda.synchronize()
    row = {
        "label": label,
        "wall_s": time.monotonic() - start,
        "cuda_stream_span_ms": begin.elapsed_time(end),
        "compiler_delta": _delta(before, _counters()),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }
    _check(guard, deadline)
    with (out / "probe_measurements.jsonl").open("a") as file:
        file.write(json.dumps(row) + "\n")
    return result, row


def _pipeline_call(pipe, case, method, state, guard, deadline, steps=8):
    from diffusers.callbacks import SD3CFGCutoffCallback
    from diffusers.models.cache_utils import CacheMixin

    _check(None, deadline)
    _reset(pipe.transformer)
    state.update(step=0, timesteps=None)
    callback = SD3CFGCutoffCallback(cutoff_step_ratio=0.5) if method == "cfg_cutoff" else None

    def step_callback(pipeline, index, timestep, values):
        if deadline is not None and time.monotonic() >= deadline:
            raise ProbeDeadline("deadline reached during pipeline smoke")
        if callback is not None:
            values = callback(pipeline, index, timestep, values)
        state["step"] = index + 1
        return values

    try:
        context = (
            CacheMixin.cache_context(pipe.transformer, "cond")
            if method == "taylorseer_context_shim"
            else nullcontext()
        )
        with context:
            return pipe(
                prompt=case["prompt"],
                height=1024,
                width=1024,
                num_inference_steps=steps,
                guidance_scale=7.0,
                max_sequence_length=256,
                generator=torch.Generator(device="cpu").manual_seed(int(case.get("seed", 42))),
                callback_on_step_end=step_callback,
                callback_on_step_end_tensor_inputs=["prompt_embeds", "pooled_prompt_embeds"],
                output_type="pil",
            )
    finally:
        _reset(pipe.transformer)
        pipe._guidance_scale = 7.0


def run_interface_probes(pipe, cases, out, guard=None, deadline=None):
    from diffusers.hooks import (
        FasterCacheConfig,
        FirstBlockCacheConfig,
        TaylorSeerCacheConfig,
        apply_faster_cache,
        apply_first_block_cache,
        apply_taylorseer_cache,
    )

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    methods = ("stock", "cfg_cutoff", "first_block_cache", "taylorseer", "taylorseer_context_shim", "faster_cache")
    result = {
        "steps": 8,
        "scope": "preliminary eager API smoke; not 28-step latency or quality evidence",
        "timing_scope": "full pipeline including harness cache reset; GPU guard and image saving excluded",
        "cases": cases[:2],
        "compatibility": static_compatibility(pipe),
        "methods": {
            method: {"status": "pending", "compiled_status": "not_run_bounded_budget", "execution": "eager"}
            for method in methods
        },
        "cfg_cache_combinations": {
            "cfg_cutoff_taylorseer_context_shim": {
                "status": "incompatible_static",
                "reason": "TaylorSeer.predict returns cached batch-two attention after CFG shrinks to one; no batch slicing in official prediction path",
                "compiled_status": "not_run_eager_source_incompatible",
            },
            "cfg_cutoff_faster_cache": {
                "status": "incompatible_static",
                "reason": "FasterCacheDenoiserHook assumes unconditional/conditional chunk(2) throughout; no CFG-off switch for a one-element batch",
                "compiled_status": "not_run_eager_source_incompatible",
            },
        },
    }
    _write(out / "interface_probes.json", result)
    original_compiled = getattr(pipe.transformer, "_compiled_call_impl", None)
    pipe.transformer._compiled_call_impl = None
    try:
        for method in methods:
            _check(guard, deadline)
            state = {"step": 0, "timesteps": None}
            row = {
                "status": "started",
                "smokes": [],
                "timings": [],
                "execution": "eager",
                "compiled_status": "not_run_bounded_budget",
            }
            result["methods"][method] = row
            _write(out / "interface_probes.json", result)
            try:
                with _isolated_hooks(pipe.transformer):
                    if method == "first_block_cache":
                        compatibility = result["compatibility"][method]
                        if (
                            compatibility["sd3_tail_returns_none_context"]
                            and compatibility["tail_hook_subtracts_context"]
                        ):
                            row.update(
                                status="incompatible_static",
                                error="Official FBC tail hook subtracts None encoder output from the head encoder tensor",
                            )
                            continue
                        apply_first_block_cache(pipe.transformer, FirstBlockCacheConfig(threshold=0.05))
                    elif method in ("taylorseer", "taylorseer_context_shim"):
                        apply_taylorseer_cache(
                            pipe.transformer,
                            TaylorSeerCacheConfig(
                                cache_interval=3, disable_cache_before_step=3, taylor_factors_dtype=torch.float16
                            ),
                        )
                        row["context_integration"] = (
                            "official CacheMixin.cache_context invoked by harness"
                            if method.endswith("shim")
                            else "raw official apply API, no context integration"
                        )
                    elif method == "faster_cache":

                        def current_timestep():
                            if state["timesteps"] is None:
                                state["timesteps"] = pipe.scheduler.timesteps.detach().cpu().tolist()
                            return state["timesteps"][state["step"]]

                        config = FasterCacheConfig(
                            tensor_format="BCHW",
                            current_timestep_callback=current_timestep,
                            spatial_attention_block_identifiers=(r"^transformer_blocks\.[0-9]+\.attn$",),
                            _unconditional_conditional_input_kwargs_identifiers=[
                                "hidden_states",
                                "encoder_hidden_states",
                                "timestep",
                                "pooled_projections",
                            ],
                        )
                        apply_faster_cache(pipe.transformer, config)
                    row["installed_hooks"] = _registry_hooks(pipe.transformer)
                    for index in (0, 1, 0):
                        _check(guard, deadline)
                        with _count_compute(pipe.transformer) as counts:
                            value = _pipeline_call(pipe, cases[index], method, state, guard, deadline)
                        torch.cuda.synchronize()
                        _check(guard, deadline)
                        image = value.images[0]
                        image.save(out / f"{method}_smoke{len(row['smokes'])}_case{index}.png")
                        row["smokes"].append(
                            {"case_index": index, "pixel_sha256": _image_digest(image), "compute_counts": dict(counts)}
                        )
                        del value
                    row["prompt0_replay_identical"] = (
                        row["smokes"][0]["pixel_sha256"] == row["smokes"][2]["pixel_sha256"]
                    )
                    for repeat in range(2):
                        value, measurement = _measure(
                            lambda: _pipeline_call(pipe, cases[repeat], method, state, guard, deadline),
                            f"interface/{method}/case{repeat}",
                            out,
                            guard,
                            deadline,
                        )
                        row["timings"].append(measurement)
                        del value
                    row["status"] = "passed" if row["prompt0_replay_identical"] else "failed_prompt_replay"
            except ProbeDeadline:
                row["status"] = "deadline"
                raise
            except TimeoutError:
                row["status"] = "outer_timeout"
                raise
            except Exception as error:
                if "out of memory" in str(error).lower() or any(
                    cls.__name__ == "GPUContentionError" for cls in type(error).__mro__
                ):
                    row.update(status="aborted", error_type=type(error).__name__, error=str(error))
                    raise
                row.update(
                    status="incompatible",
                    error_type=type(error).__name__,
                    error=str(error),
                    traceback=traceback.format_exc(),
                )
            finally:
                _write(out / "interface_probes.json", result)
    finally:
        pipe.transformer._compiled_call_impl = original_compiled
        pipe._guidance_scale = 7.0
        for row in result["methods"].values():
            if row["status"] == "pending":
                row["status"] = "not_run_budget_or_abort"
        _write(out / "interface_probes.json", result)
    return result


def _capture_inputs(pipe, case, guard, deadline):
    _check(guard, deadline)
    captured = {}

    def capture(module, args, kwargs):
        if not captured:
            if args:
                raise RuntimeError("Expected official SD3 pipeline to pass Transformer inputs by keyword")
            captured.update(
                {
                    key: (value.detach() if key == "timestep" else value.detach().clone())
                    if torch.is_tensor(value)
                    else value
                    for key, value in kwargs.items()
                }
            )

    handle = pipe.transformer.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        value = _pipeline_call(pipe, case, "stock", {}, guard, deadline, steps=8)
        del value
    finally:
        handle.remove()
    if not captured or captured["hidden_states"].shape[0] != 2:
        raise RuntimeError("Expected a real CFG=7 SD3 first-step Transformer batch of two")
    return captured


def run_compiled_cfg_sanity(pipe, cases, out, guard=None, deadline=None):
    out = Path(out)
    compiled = pipe.transformer._compiled_call_impl
    result = {
        "status": "started",
        "steps": 8,
        "method": "official SD3CFGCutoffCallback(0.5)",
        "scope": "compiled preliminary sanity with warmed BS1/BS2; cache compilation not tested",
        "smokes": [],
        "timings": [],
    }
    _write(out / "compiled_cfg_cutoff_probes.json", result)
    try:
        for index in (0, 1, 0):
            _check(guard, deadline)
            batches = []

            def observe(*args, **kwargs):
                hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                batches.append(int(hidden.shape[0]))
                return compiled(*args, **kwargs)

            before = _counters()
            pipe.transformer._compiled_call_impl = observe
            try:
                value = _pipeline_call(pipe, cases[index], "cfg_cutoff", {}, guard, deadline)
                torch.cuda.synchronize()
            finally:
                pipe.transformer._compiled_call_impl = compiled
            _check(guard, deadline)
            image = value.images[0]
            image.save(out / f"compiled_cfg_cutoff_smoke{len(result['smokes'])}_case{index}.png")
            result["smokes"].append(
                {
                    "case_index": index,
                    "transformer_batches": batches,
                    "pixel_sha256": _image_digest(image),
                    "compiler_delta": _delta(before, _counters()),
                }
            )
            del value
            if batches != [2] * 5 + [1] * 3:
                raise RuntimeError(f"Official 8-step CFG cutoff produced unexpected batches: {batches}")
            _write(out / "compiled_cfg_cutoff_probes.json", result)
        result["prompt0_replay_identical"] = result["smokes"][0]["pixel_sha256"] == result["smokes"][2]["pixel_sha256"]
        for index in (0, 1):
            value, row = _measure(
                lambda: _pipeline_call(pipe, cases[index], "cfg_cutoff", {}, guard, deadline),
                f"compiled_cfg_cutoff/case{index}",
                out,
                guard,
                deadline,
            )
            result["timings"].append(row)
            del value
            _write(out / "compiled_cfg_cutoff_probes.json", result)
        result["status"] = (
            "passed"
            if result["prompt0_replay_identical"] and all(not row["compiler_delta"] for row in result["timings"])
            else "replay_or_steady_state_check_failed"
        )
    except TimeoutError:
        result["status"] = "deadline_or_outer_timeout"
        raise
    except Exception as error:
        result.update(
            status="incompatible", error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc()
        )
        if "out of memory" in str(error).lower() or any(
            cls.__name__ == "GPUContentionError" for cls in type(error).__mro__
        ):
            raise
    finally:
        pipe.transformer._compiled_call_impl = compiled
        _write(out / "compiled_cfg_cutoff_probes.json", result)
    return result


def run_transformer_probes(pipe, cases, out, guard=None, deadline=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    transformer = pipe.transformer
    original_compiled = getattr(transformer, "_compiled_call_impl", None)
    result = {
        "scope": "single Transformer forward on real first-step inputs, no scheduler/text/VAE",
        "batch_definition": "BS1=conditional branch only; BS2=unconditional+conditional of one CFG request",
        "compile_settings": {"mode": "default", "fullgraph": False},
        "variants": {
            f"{mode}_transformer_bs{batch}": {"status": "pending", "timings": []}
            for mode in ("eager", "compiled")
            for batch in (2, 1)
        },
    }
    _write(out / "transformer_probes.json", result)
    try:
        transformer._compiled_call_impl = None
        inputs = _capture_inputs(pipe, cases[0], guard, deadline)
        result["inputs"] = {
            key: {"shape": list(value.shape), "dtype": str(value.dtype), "stride": list(value.stride())}
            for key, value in inputs.items()
            if torch.is_tensor(value)
        }
        reference = {}
        for execution in ("eager", "compiled"):
            if execution == "compiled":
                _check(guard, deadline)
                if original_compiled is not None:
                    transformer._compiled_call_impl = original_compiled
                else:
                    transformer.compile(mode="default", fullgraph=False)
            for batch in (2, 1):
                _check(guard, deadline)
                label = f"{execution}_transformer_bs{batch}"
                row = {"status": "warming", "timings": []}
                result["variants"][label] = row
                _write(out / "transformer_probes.json", result)
                data = {
                    key: (value[-batch:] if key == "timestep" else value[-batch:].contiguous())
                    if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == 2
                    else value
                    for key, value in inputs.items()
                }

                def forward():
                    return transformer(**data)[0]

                torch.cuda.synchronize()
                before, start = _counters(), time.monotonic()
                for warmup in range(2):
                    value = forward()
                    torch.cuda.synchronize()
                    _check(guard, deadline)
                    if warmup == 0:
                        del value
                row["warmup_excluded_s"] = time.monotonic() - start
                row["warmup_compiler_delta"] = _delta(before, _counters())
                _check(guard, deadline)
                if execution == "eager":
                    reference[batch] = value.detach().float().cpu()
                    with _count_compute(transformer) as counts:
                        observed = forward()
                    del observed
                    row["untimed_compute_counts"] = dict(counts)
                else:
                    row["max_abs_error_vs_eager"] = float(
                        (value.detach().float().cpu() - reference[batch]).abs().max()
                    )
                del value
                row["status"] = "timing"
                for repeat in range(10):
                    value, measurement = _measure(forward, label, out, guard, deadline)
                    row["timings"].append(measurement)
                    del value
                    _write(out / "transformer_probes.json", result)
                row["statistics"] = _stats(
                    [x["wall_s"] for x in row["timings"]], batch, [x["cuda_stream_span_ms"] for x in row["timings"]]
                )
                row["status"] = (
                    "passed" if all(not x["compiler_delta"] for x in row["timings"]) else "compile_during_timing"
                )
                row["statistics"]["peak_mib"] = max(x["peak_allocated_mib"] for x in row["timings"])
                _write(out / "transformer_probes.json", result)
        if all(result["variants"][f"compiled_transformer_bs{batch}"]["status"] == "passed" for batch in (1, 2)):
            result["compiled_cfg_cutoff"] = run_compiled_cfg_sanity(pipe, cases, out, guard, deadline)
        else:
            result["compiled_cfg_cutoff"] = {"status": "not_run_unstable_compiled_bs"}
    except ProbeDeadline:
        result["status"] = "deadline"
        raise
    except Exception:
        result.update(status="failed", traceback=traceback.format_exc())
        raise
    else:
        result["status"] = "complete"
    finally:
        transformer._compiled_call_impl = original_compiled
        for row in result["variants"].values():
            if row["status"] in ("pending", "warming", "timing"):
                row["status"] = "not_run_or_incomplete_budget_or_abort"
        _write(out / "transformer_probes.json", result)
    return result


def run_probes(pipe, cases, out, guard=None, deadline=None):
    if len(cases) < 2 or any(not isinstance(case.get("prompt"), str) for case in cases[:2]):
        raise ValueError("Two real smoke prompt records are required")
    for component_name in ("transformer", "vae", "text_encoder", "text_encoder_2", "text_encoder_3"):
        component = getattr(pipe, component_name, None)
        if component is not None and next(component.parameters()).dtype != torch.float16:
            raise ValueError(f"{component_name} must use FP16 before run_probes")
    with torch.no_grad():
        interfaces = run_interface_probes(pipe, cases, out, guard, deadline)
        transformer = run_transformer_probes(pipe, cases, out, guard, deadline)
    return {"interfaces": interfaces, "transformer": transformer}
