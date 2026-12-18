# Phase 1: reproducible quantization baseline

User specification: SD3 Medium, FP16 reference A, real FP8 B, single H100,
PartiPrompts 20/50/200 prompts, formal evaluation with two seeds. C/D are
reserved and must fail explicitly until methods are supplied.

Implementation decisions: use the checked-out Diffusers official TorchAoConfig
with Float8DynamicActivationFloat8WeightConfig for the denoiser only. Remaining
components stay FP16. No pipeline or scheduler source changes. Use an independent
clone and venv, and bind one GPU by UUID. No commits or publication in this task.

Alternatives: weight-only FP8 does not establish FP8 arithmetic; fake quantization
does not meet B. SDXL is an explicitly labeled optional alternative pending user
selection, because official SD3 files currently return HTTP 401 without HF login.

- [x] Environment: pinned PyTorch/TorchAO pair, editable local Diffusers, dependency lock.
- [x] Data: pin dataset revision, deduplicate text, deterministic disjoint calibration/debug/initial/formal splits.
- [x] Execution: matched A/B settings, fresh generators, full pipeline timing, warmups, repeats, synchronization, memory peaks, immutable metadata. Validated on tiny fixture.
- [x] Evidence: FP8 inventory and actual FP8 scaled GEMM trace on random SD3 and tiny fixture, clearly separated from pretrained validation.
- [x] Evaluation: paired CLIPScore/LPIPS, timing statistics, speedup, images and comparison sheets, completeness checks. Validated on tiny fixture.
- [x] Software verification: 17 CPU tests, GPU kernel probe, tiny fixture full pipeline and repeat execution.
- [x] SD3 Medium access authorized; 15.505 GB downloaded under project cache and LFS SHA256 checked.
- [x] Pretrained SD3 A/B full pipeline precheck: 1024x1024, 28 steps, one prompt, 3 repeats, actual FP8 compute verified. Eager FP8 slower and visibly degraded; raw results retained.
- [x] Project GCC/G++ 13.4 installed and tested; native compiled SD3 FP8 trace verified through dtype, direct CUDA correlation, and compiled-region containment.
- [x] Raw eager and matched compile debug20 runs completed. Shared GPU measurements retained and explicitly not treated as clean speedup evidence. 28 CPU tests cover protocol/artifact/FP8-trace/GPU-guard behavior.
- [x] Guarded debug20, initial50, formal200x2 completed on 2026-11-17 12:22:30 UTC; all 6 runs complete with one-process observations at each guard check. No second GPU and no changes to other jobs.
- [x] On 2026-11-18 audited all image/source/manifest hashes, pairs, repeats, comparison counts, compiled FP8 trace associations, and speedup arithmetic; all passed. CPU suite: 28 passed.
- [ ] Research follow-up: FP8 formal mean speedup is 0.904774x (no overall acceleration), tail latency cause unresolved, cross-process FP8 bitwise identity not established. C/D remain undefined; no algorithms fabricated.

Review focus: reject mismatched configs/manifests; reject incomplete paired runs;
never overwrite an existing run; disallow silent BF16 or simulated FP8 fallback;
label shared-GPU measurements; record metric preprocessing and text truncation.

Initial inspection: fork HEAD 86ef420b17363c28e36ebad6b58555e9aa8feda2,
Diffusers 0.42.0.dev0, TorchAO >=0.15 required. Base environment torch 2.6.0
is left untouched. Driver 550.127.08, H100 80GB SM90, all eight GPUs have
existing allocations. Use physical GPU 5 (UUID ending 1565) only; shared GPU.
SD3 model_index.json returned HTTP 401; PartiPrompts publicly accessible.

Progress and actual results are recorded in VALIDATION.md, not inferred from this plan.
