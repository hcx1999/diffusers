"""FBC experiments for the stock SD3 pipeline, split into two static graphs."""

import argparse
import gc
import json
import signal
import statistics
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from accel_search import BASE, BASE28, configure, paired_results, quality_screen, read_json
from data_quality import score_saved_images
from diagnose import compiler_counters
from p0_sd3 import candidate, measure
from protocol import GPUContentionError
from sd3_fbc import sd3_first_block_cache
from sd3_runtime import claim_idle_gpu, compiler_activity, generation_kwargs, load_pipeline, write_csv, write_json

from diffusers.callbacks import SD3CFGCutoffCallback


ROOT = Path(__file__).resolve().parent


class StaticBlocks:
    """Pure tensor graphs for SD3's first joint block and residual stack."""

    def __init__(self, model, compile_graphs=True):
        self.model = model
        self.head = self.first
        self.tail = self.remaining
        if compile_graphs:
            self.head = torch.compile(self.head, mode="default", fullgraph=True, dynamic=False)
            self.tail = torch.compile(self.tail, mode="default", fullgraph=True, dynamic=False)

    def first(self, latent, context, pooled, timestep):
        model = self.model
        embedding = model.time_text_embed(timestep, pooled)
        state = model.pos_embed(latent).contiguous()
        text = model.context_embedder(context)
        text, head = model.transformer_blocks[0](state, text, embedding)
        return head, text, embedding, head - state

    def remaining(self, hidden, text, temb):
        for block in self.model.transformer_blocks[1:]:
            text, hidden = block(hidden, text, temb)
        return hidden


class FBCRequest:
    """The Python wrapper owns state, including reset at a real CFG shape change."""

    def __init__(self, blocks, threshold):
        self.blocks = blocks
        self.threshold = threshold
        self.shape = None
        self.previous_residual = None
        self.previous_tail = None
        self.batches = []
        self.hits = []

    def __call__(
        self,
        *,
        hidden_states,
        encoder_hidden_states,
        pooled_projections,
        timestep,
        joint_attention_kwargs=None,
        return_dict=False,
        **other,
    ):
        if joint_attention_kwargs or return_dict or any(value is not None for value in other.values()):
            raise ValueError("Static FBC handles unmodified SD3 text-to-image conditioning only")
        shape = hidden_states.shape
        if self.shape != shape:
            self.previous_residual = self.previous_tail = None
            self.shape = shape
        self.batches.append(shape[0])
        head, text, temb, residual = self.blocks.head(
            hidden_states, encoder_hidden_states, pooled_projections, timestep
        )
        cached = self.previous_residual is not None and self.threshold > 0
        if cached:
            numerator = (residual - self.previous_residual).abs().mean(dtype=torch.float32)
            denominator = self.previous_residual.abs().mean(dtype=torch.float32).clamp_min(1e-8)
            cached = bool((numerator / denominator <= self.threshold).item())
        self.hits.append(cached)
        if cached:
            hidden = head + self.previous_tail
        else:
            hidden = self.blocks.tail(head, text, temb)
            self.previous_residual = residual
            self.previous_tail = hidden - head
        model = self.blocks.model
        hidden = model.proj_out(model.norm_out(hidden, temb))
        patch_size = model.config.patch_size
        h, w = shape[-2] // patch_size, shape[-1] // patch_size
        hidden = hidden.reshape(shape[0], h, w, patch_size, patch_size, model.out_channels)
        hidden = torch.einsum("nhwpqc->nchpwq", hidden)
        return (hidden.reshape(shape[0], model.out_channels, h * patch_size, w * patch_size),)


class Budget:
    def __init__(self, seconds):
        self.end = time.monotonic() + seconds

    def check(self):
        if time.monotonic() >= self.end:
            raise TimeoutError("FBC experiment budget reached")


def spec(name, steps, shift, family="stock", threshold=None, cutoff=None):
    return candidate(
        name,
        family,
        {"threshold": threshold, "cutoff": cutoff},
        steps,
        shift,
        mode="eager" if family == "eager_fbc" else "compiled",
    )


def anchors():
    return [
        spec(BASE28, 28, 3.0),
        spec("stock_s20_shift4", 20, 4.0),
    ]


def probe_methods(family):
    return [
        *anchors(),
        spec(f"{family}_s28_t006", 28, 3.0, family, 0.06),
        spec(f"{family}_s20_t006", 20, 4.0, family, 0.06),
        spec(f"{family}_s20_t010", 20, 4.0, family, 0.10),
        *([spec("static_s20_t006_cut12", 20, 4.0, family, 0.06, 12)] if family == "static_fbc" else []),
    ]


def screen_methods(family):
    methods = [*anchors(), spec("stock_s10_shift4", 10, 4.0), spec("stock_s8_shift5", 8, 5.0)]
    if family == "static_fbc":
        methods.extend(spec(f"stock_s{steps}_shift3", steps, 3.0) for steps in (12, 14, 16, 18))
    for threshold in (0.04, 0.06, 0.08, 0.10):
        methods.extend(
            spec(f"{family}_s{steps}_t{threshold:g}", steps, shift, family, threshold)
            for steps, shift in ((28, 3.0), (20, 4.0))
        )
    methods.extend(
        spec(f"{family}_s20_t{t:g}_cut{cut}", 20, 4.0, family, t, cut) for t in (0.04, 0.06, 0.08) for cut in (10, 13)
    )
    return methods


def make_infer(blocks):
    def run(pipe, config, method, case, compiled, schedulers, check, count=False):
        check()
        model = pipe.transformer
        pipe.scheduler = schedulers[method["name"]]
        family = method["family"]
        params = method["value"]
        batches, hits = [], []
        extra = {}
        if params["cutoff"] is not None:
            extra["callback_on_step_end"] = SD3CFGCutoffCallback(
                cutoff_step_ratio=None, cutoff_step_index=params["cutoff"] - 1
            )
        kwargs = generation_kwargs(config, case, num_inference_steps=method["steps"], **extra)
        with ExitStack() as stack:
            if family == "static_fbc":
                fn = FBCRequest(blocks, params["threshold"])
                batches, hits = fn.batches, fn.hits
            else:
                raw = compiled if family == "stock" and method["mode"] == "compiled" else model._call_impl
                cache_scope = stack.enter_context(ExitStack())
                hook = None

                def fn(**feed):
                    nonlocal hook
                    batch = int(feed["hidden_states"].shape[0])
                    if family == "eager_fbc" and (not batches or batches[-1] != batch):
                        from diffusers.hooks.first_block_cache import _FBC_LEADER_BLOCK_HOOK

                        cache_scope.close()
                        cache_scope.enter_context(sd3_first_block_cache(model, params["threshold"]))
                        hook = model.transformer_blocks[0]._diffusers_hook.get_hook(_FBC_LEADER_BLOCK_HOOK)
                    batches.append(batch)
                    result = raw(**feed)
                    if hook is not None:
                        hits.append(not hook.state_manager.get_state().should_compute)
                    return result

            stack.enter_context(patch.object(model, "_compiled_call_impl", fn))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = compiler_counters()
            started = time.perf_counter()
            image = pipe(**kwargs).images[0]
            torch.cuda.synchronize()
            latency = (time.perf_counter() - started) * 1000
            delta = compiler_activity(before, compiler_counters())
            peak = torch.cuda.max_memory_allocated() / 2**20
        check()
        n = method["steps"]
        cutoff = params["cutoff"]
        expected = [2] * n if cutoff is None else [2] * cutoff + [1] * (n - cutoff)
        if batches != expected or (family != "stock" and len(hits) != n):
            raise RuntimeError(f"Unexpected real batches or cache-step trace {batches}, {hits}")
        if hits and (hits[0] or cutoff is not None and hits[cutoff]):
            raise RuntimeError("The first step on each batch shape must evaluate all blocks")
        return image, {
            "method": method["name"],
            "case": case["id"],
            "seed": case["seed"],
            "steps": n,
            "latency_ms": latency,
            "peak_mib": peak,
            "transformer_batches": batches,
            "conditional_evaluations": n,
            "unconditional_evaluations": batches.count(2),
            "cache_hits": sum(hits),
            "cache_hits_by_step": hits,
            "executed_block_forwards": len(model.transformer_blocks) * n
            - (len(model.transformer_blocks) - 1) * sum(hits),
            "compiler_delta": delta,
        }

    return run


def compile_guard(*_):
    raise TimeoutError("FBC experiment budget reached")


def probe_is_useful(rows):
    by_name = {r["name"]: r for r in rows}
    useful = []
    for r in rows:
        if r["family"] == "stock":
            continue
        same_step = by_name[BASE28 if r["steps"] == 28 else "stock_s20_shift4"]
        if r["mean_ms"] < min(same_step["mean_ms"] * 0.97, 1388.119 * 0.95) and r.get("mean_cache_hits", 0) > 0:
            useful.append(r)
    return useful


def add_counts(rows, target):
    from collections import defaultdict

    aggregate = defaultdict(list)
    for line in (target / "calls.jsonl").open():
        row = json.loads(line)
        aggregate[row["method"]].append(row)
    for r in rows:
        logs = aggregate[r["name"]]
        r["mean_cache_hits"] = statistics.mean(a["cache_hits"] for a in logs)
        r["mean_block_forwards"] = statistics.mean(a["executed_block_forwards"] for a in logs)
        r["speedup_vs_1388ms"] = 1388.1191566666666 / r["mean_ms"]
    return rows


def select_screen(rows):
    control20 = next(r for r in rows if r["name"] == "stock_s20_shift4")
    control28 = next(r for r in rows if r["name"] == BASE28)
    eligible = [
        r
        for r in rows
        if r["family"] != "stock"
        and r["mean_ms"] <= (control28 if r["steps"] == 28 else control20)["mean_ms"] * 0.97
        and r["hpsv2_1"] >= control28["hpsv2_1"] * 0.975
        and r["clipscore"] >= control28["clipscore"] - 0.3
        and r["mean_cache_hits"] > 0
    ]
    result = []
    for group in (
        [r for r in eligible if r["steps"] == 28],
        [r for r in eligible if r["steps"] == 20 and r["value"]["cutoff"] is None],
        [r for r in eligible if r["value"]["cutoff"] is not None],
    ):
        if group:
            result.append(min(group, key=lambda r: r["mean_ms"]))
    return [{k: r[k] for k in candidate("template")} for r in result]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("probe", "smoke", "validation"), required=True)
    parser.add_argument("--backend", choices=("static_fbc", "eager_fbc"), required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    config = read_json(ROOT / "config.json")
    manifest = read_json(ROOT / "outputs/preparation/manifest.json")
    cases = manifest["validation"] if args.phase == "validation" else manifest["smoke"]
    phase1 = read_json(BASE / "stock_controls.json")
    budget = Budget(args.budget)
    state = {"status": "running", "phase": args.phase, "backend": args.backend, "budget_s": args.budget}
    begin = time.monotonic()
    signal.setitimer(signal.ITIMER_REAL, args.budget)
    try:
        configure()
        guard, env = claim_idle_gpu()
        env_path = out / "environment.json"
        if env_path.exists() and read_json(env_path)["cuda_visible_devices"] != env["cuda_visible_devices"]:
            raise ValueError("A resumed benchmark must use the same H100")
        write_json(env_path, env)
        state["gpu_uuid"] = env["cuda_visible_devices"]
        write_json(out / "metadata.json", state)

        def check():
            guard()
            budget.check()

        pipe = load_pipeline(config)
        check()
        pipe.transformer.compile(mode=config["compile_mode"], fullgraph=config["fullgraph"])
        compiled = pipe.transformer._compiled_call_impl
        if json.loads(json.dumps(compiled.get_compiler_config())) != read_json(BASE / "compiled_options.json"):
            raise ValueError("Compiled baseline options changed")
        from torch._dynamo import config as dynamo

        dynamo.fail_on_recompile_limit_hit = True
        blocks = StaticBlocks(pipe.transformer) if args.backend == "static_fbc" else None
        if args.phase == "probe":
            cases = cases[:2]
            methods = probe_methods(args.backend)
        elif args.phase == "smoke":
            methods = screen_methods(args.backend)
        else:
            if args.source is None:
                raise ValueError("Validation requires a frozen Smoke selection")
            picked = read_json(args.source / "selection.json")["methods"]
            if not picked:
                raise ValueError("Smoke produced no candidates meeting the quality gate")
            names = {
                "stock_s8_shift5",
                "stock_s10_shift4",
                "stock_s12_shift3",
                "stock_s14_shift3",
                "stock_s16_shift3",
                "stock_s18_shift3",
            }
            methods = [
                *anchors(),
                *(spec(r["name"], r["steps"], r["shift"]) for r in phase1 if r["name"] in names),
                *picked,
            ]
        target = out / ("validation120" if args.phase == "validation" else args.phase)
        runner = make_infer(blocks)
        with patch("p0_sd3.infer", runner):
            rows = measure(
                pipe,
                config,
                methods,
                cases,
                target,
                compiled,
                dict(pipe.scheduler.config),
                check,
                reject_unsteady=True,
                preserve_order=args.phase == "probe",
            )
        rows = add_counts(rows, target)
        write_csv(out / "latency.csv", rows)
        if args.phase == "probe":
            useful = probe_is_useful(rows)
            write_json(
                out / "decision.json",
                {
                    "useful": bool(useful),
                    "candidates": useful,
                    "minimum_extra_same_step_speed_reduction": 0.03,
                    "outperform_1388_by": 0.05,
                },
            )
        else:
            del runner, blocks, compiled, pipe
            gc.collect()
            torch.cuda.empty_cache()
            if args.phase == "smoke":
                quality_screen(target, cases, rows, check)
                write_json(
                    out / "selection.json",
                    {"methods": select_screen(rows), "minimum_hps_ratio": 0.975, "maximum_clip_loss": 0.3},
                )
                write_csv(out / "smoke_summary.csv", rows)
            else:
                scores = score_saved_images(
                    target,
                    cases,
                    [r["name"] for r in rows],
                    BASE28,
                    ROOT / "outputs/preparation/references/validation",
                    check,
                )
                results = [{**r, **scores[r["name"]]} for r in rows]
                paired_results(out, results, 1388.1191566666666)
                write_csv(out / "validation_summary.csv", sorted(results, key=lambda r: r["mean_ms"]))
                from accel_search_report import render

                render(out)
        state["status"] = "complete"
    except GPUContentionError as error:
        state.update(status="interrupted", error=str(error))
        return 75
    except TimeoutError as error:
        state.update(status="timed_out", error=str(error))
        return 124
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        state["gpu_session_seconds"] = time.monotonic() - begin
        write_json(out / "metadata.json", state)


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, compile_guard)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    raise SystemExit(main())
