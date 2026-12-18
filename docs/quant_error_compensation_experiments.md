# Diffusion Inference Acceleration & Quantization Experiments

This branch (`research/quant-error-compensation`) archives the self-contained research projects, evaluation scripts, unit tests, and final reports developed on top of Diffusers (without modifying core Diffusers pipeline or scheduler source files).

## Reports

- **[SD3 Medium Training-Free Inference Acceleration — Held-Out 500 Final Report](sd3_medium_heldout500_final_report.md)**: Split-compiled FirstBlockCache (`FBC 0.06` / `FBC 0.08`) evaluated on 500 held-out MJHQ prompts on H100 (`2.209×` vs. Eager 28-step, `1.784×` vs. Compiled 28-step; paired bootstrap against 14-step and 12-step step-reduction baselines).
- **[SD3 Medium FirstBlockCache Probe & Validation Report](sd3_medium_first_block_cache_report.md)**: Compatibility probes, 12-prompt smoke sweeps, and 120-prompt MJHQ validation.

## Research Subprojects

| Directory | Focus | Entrypoint / Key Reports |
|---|---|---|
| [`examples/research_projects/sd3_accel/`](../examples/research_projects/sd3_accel/) | SD3 Medium FP16 training-free inference acceleration (split-compiled FirstBlockCache, step/shift controls, CFG reuse/cutoff, held-out 500 benchmark) | [`README.md`](../examples/research_projects/sd3_accel/README.md), [`PLAN.md`](../examples/research_projects/sd3_accel/PLAN.md), [`PREFLIGHT.md`](../examples/research_projects/sd3_accel/PREFLIGHT.md) |
| [`examples/research_projects/quant_error_compensation/`](../examples/research_projects/quant_error_compensation/) | SD3 Medium FP16 vs. TorchAO FP8 A/B latency, tail-stall diagnosis, cross-process stability, and CLIPScore/LPIPS quality audits | [`README.md`](../examples/research_projects/quant_error_compensation/README.md), [`SD3_RESULTS.md`](../examples/research_projects/quant_error_compensation/SD3_RESULTS.md), [`STABILITY_RESULTS.md`](../examples/research_projects/quant_error_compensation/STABILITY_RESULTS.md), [`QUALITY_RESULTS.md`](../examples/research_projects/quant_error_compensation/QUALITY_RESULTS.md), [`PERFORMANCE_DIAGNOSIS.md`](../examples/research_projects/quant_error_compensation/PERFORMANCE_DIAGNOSIS.md) |
| [`examples/research_projects/qsched/`](../examples/research_projects/qsched/) | SDXL-Turbo Q-Sched quantization & FP16 few-step schedule adaptation experiments | [`README.md`](../examples/research_projects/qsched/README.md), [`FP16_REPORT.md`](../examples/research_projects/qsched/FP16_REPORT.md), [`PLAN.md`](../examples/research_projects/qsched/PLAN.md) |

## Repository Hygiene

Large generated image dumps, `.tar` checkpoint archives, `.npy` Inception feature caches, raw profiler traces, local virtual environments, and downloaded model weights remain excluded via project-local `.gitignore` files. Only source code, configs, prompt manifests, unit tests, reports, and compact final summary tables/figures referenced by the reports are tracked.
