# SDXL-Turbo Q-Sched experiments

This independent research example uses the existing Diffusers checkout and
the environment from `../quant_error_compensation/env.sh`. Research data are
written to new directories in `outputs/`. The experiment uses one H100.

The W8A8 Transformer-block experiments below are an adaptation study. They
match the released Euler update but use different quantization coverage,
JAQ ingredients, search budget, and evaluation subsets from the paper's
SDXL-Turbo results.

## Released baseline and paper comparison

The paper's Appendix B Table 6 uses MJHQ and reports FP16 FID 25.48, plain
W4A8 25.75, and Q-Sched W4A8 21.41. The corresponding W8A8 results are 25.49
and 26.34. Table 11 compares W4A8 with and without Q-Sched on an RTX A6000.
The stock search script requests W4A8 and 25 sDCI prompts, while the paper
describes 20. The stock image-collection script specifies W4A4 and explicit
four-endpoint coefficients. Those fixed numbers apply to the released
W4A4 run. The release does not identify them as the Table 6 W4A8 coefficients.

`official_baseline.py` calls the released quantizer and scheduler directly.
The default A/B/C run holds SDXL-Turbo, 512², four UNet calls, trailing
Euler ancestral, CFG 0 and initial CUDA noise fixed across methods. It
uses the release's W4A4 start-to-end sample sequence 1.012→0.967 and
model-output sequence 0.955→1.099. It runs the current local dependency
versions on H100. A 12-prompt subset is an integration check. Kernel
precision and wall-clock performance require independent measurements.

```bash
bash run_official_baseline.sh outputs/my_release_smoke --count 12
```

For the W4A8 paper comparison, `calibrate_official_w4a8.py` uses the public
TorchAO W4A8 quantizer, the release's endpoint grid with terminal coefficients
fixed at 1, and the paper's preference-JAQ (AQ-MAP + 2×HPSv2.1). It selects
the highest JAQ directly. The release's `kclip2` branch computes JAQ but its
final max expression indexes the stored score vector. That selection issue
is corrected here. The code caches the HPS model's strictly loaded state
between scores. Its grid defaults to 50×50 on 20 sDCI prompts. The first
trial records the measured search-time estimate.

```bash
source ../quant_error_compensation/env.sh
export PYTHONPATH="$PWD/../quant_error_compensation:$QEC_WORKSPACE_DIR/cache/qsched-official-deps:$QEC_WORKSPACE_DIR/references/Q-Refine:${PYTHONPATH:-}"
# Set CUDA_VISIBLE_DEVICES to one idle H100's UUID before running calibration.
python calibrate_official_w4a8.py --output outputs/my_w4a8_calibration
bash run_official_baseline.sh outputs/my_w4a8_eval --count 5000 \
  --references outputs/preparation/official_mjhq5000_refs/test \
  --w4a8-calibration outputs/my_w4a8_calibration
```

The HPSv2.1 checkpoint is pinned to Hugging Face revision
`697403c78157020a1ae59d23f111aa58ced35b0a`. AQ-MAP uses Q-Refine revision
`c74c5de75ff570d07de01bae771016580630139a` and its published CS-ViT-B/16
weights. The full ordered 5,000-prompt manifest is reconstructed from
the source's shuffle-then-sort recipe. Reference images are the
corresponding MJHQ originals. The release references an FID statistics
file without shipping it. FID reported by this runner identifies the
reference count and recomputes features from the JPEGs.

The released W4A4 smoke finished with 72 timed calls on GPU 2. The three
mean times (FP16, W4A4, released coefficients) were 0.429 s, 1.370 s and
1.369 s. Their CLIPScores were 26.97, 25.53 and 26.16. This confirms the
released generation path on the 12-prompt subset. See
`outputs/released_w4a4_baseline_20261126/attempt1/RESULTS.md`.

The W4A8 preference-JAQ pilot uses nine candidates on the 20 sDCI prompts.
The full-grid launcher measures the pilot trial median against its GPU
budget and waits for that GPU to be idle. Completed full-grid trials are
logged as JSONL and reused after a contention interruption on the same GPU.

```bash
bash run_paper_w4a8_grid.sh outputs/paper_w4a8_pilot_20261127 outputs/my_grid50 <gpu_hours>
```

## Source alignment

| Item | Published setting | Local setting |
|---|---|---|
| Model | SDXL-Turbo, 4 steps, CFG 0 | `stabilityai/sdxl-turbo` revision `71153311d3dbb46851df1931d3ca6e939de83304`, FP16 variant, 512² |
| Quantization | Table 3 compares W8A8, Appendix B also reports W4A8. The released grid script uses TorchAO W4A8. The released image collection command specifies W4A4. | Dynamic per-token symmetric INT8 activations and per-output-channel symmetric INT8 weights on U-Net Linear layers. Second candidate uses per-channel packed INT4 weights and INT8 activations via Marlin QQQ, restricted to compatible Linear shapes. Convolutions, VAE and text encoders retain their native precision. |
| Solver | Euler ancestral, trailing spacing, epsilon prediction; beta schedule scaled-linear 0.00085 to 0.012 | Same parameters via a local Diffusers subclass. Default 4-step times 999,749,499,249. Custom schedules keep 999 as the first timestep and strictly decrease. |
| Coefficients | Eq. 4 uses sample and model-output scalars. Algorithm 1 uses four endpoints. Released grid fixes the last value of each sequence to 1 and searches starts. | Release-style coarse grid followed by four-endpoint refinement. Bounds [0.8,1.2]. Each coefficient multiplies either the state or predicted noise at the Euler update, after the U-Net call. |
| Optimization | Grid, Nevergrad OnePlusOne and NGOpt. Release script requests 50×50 on 25 prompts; paper describes 20 prompts. | 5×5 on first 20 pinned sDCI prompts, then 24 evaluations per refinement arm with an explicit bounded (1+1) search. The original linear and independent arms start from the same grid result. Times-only, coefficients-only and joint use the same Method 1 initialization and budgets. |
| Objective | JAQ = TC + 2×IQ. The paper uses AQ-MAP and HPSv2 for Turbo and describes a CLIPScore + CLIP-IQA variant. | CLIP-based JAQ with the cached ViT-L/14 for semantic and Good/Bad-photo anchor scores. Normalize CLIPScore to [0,1] before combining. This is an objective and model-backbone adaptation of the paper's CLIP-based variant. |
| Data | sDCI calibration and 5,000 MJHQ prompts. COCO-30k applies to the consistency-model experiments. | Rebuild the official 5,000 pool via shuffle(seed 0), first 5,000, sort. Shuffle it deterministically, deduplicate prompts across partitions, reserve 12 smoke, 120 validation, 500 test. Use the same fresh CPU RNG seed for each matched call, including ancestral noise. |
| Timing | RTX A6000, average of ten runs after three warmups. | H100 with per-prompt paired and rotated order, two repeats, CUDA synchronization and compute-process guards. Profiling uses a separate call. Score and save PNGs after timing the entire split. |

Sources: [PMLR paper and appendices](https://proceedings.mlr.press/v306/frumkin26a.html),
[Q-Sched source at 1bff558](https://github.com/enyac-group/q-sched/tree/1bff558a7332430848331b854af78003018c4e33),
[TorchAO 0.15](https://github.com/pytorch/ao/tree/v0.15.0).
The paper's latency paragraph mentions bitsandbytes and the released W8A8/W4A8
code calls TorchAO. The experiment follows the source-code path and records
actual CUDA kernel evidence. The released W4A8 default PlainLayout is not used
as evidence of packed low-bit GEMM. This is a scheduler replication with
backend, objective, budget, GPU and evaluation sample differences.

For epsilon prediction the ancestral update is algebraically
`x_next = c_sample*x + (sigma_down-sigma)*c_model*epsilon + sigma_up*z`.
The implementation preserves the ordering and casts of the upstream Euler
update by scaling its two inputs. The initial latent and model inputs use
the solver's usual sigma scaling. Method 1 optimizes the per-step pairs.
Method 2 tests times only, coefficient refinement only, and joint refinement.
Method 3 refits the schedules at three and two steps, retaining each step
count's raw and linear Q-Sched controls. No model training is required.

## Run

Use the existing pinned Diffusers/PyTorch/TorchAO environment. The extra
packages in this example are pytorch-fid 0.3.0 and matplotlib 3.10.8.

```bash
cd examples/research_projects/qsched
source ../quant_error_compensation/env.sh
export PYTHONPATH="$PWD/../quant_error_compensation:${PYTHONPATH:-}"
python -m pip install -r requirements.txt
python prepare.py --references
PYTHONPATH="$PWD:$PYTHONPATH" python -m pytest -q tests
bash run.sh outputs/my_run
```

Use `--smoke-only` to stop after A/B/C smoke. `--backend` selects an explicit
backend for reproduction. The launcher waits until an H100 has no compute
processes and starts once on its UUID. Checks before and after calls detect
observed contention. The run first probes real CUDA GEMMs and synchronized
speed. If no verified 4-step speedup is measured, an end-to-end 2-step
advantage over 4-step FP16 can qualify a backend for Method 3, explicitly
distinguished from a same-step quantization advantage. If neither is observed,
the run keeps the measurements and stops before the main search.

Search appends trial parameters and per-prompt scores to `search.jsonl`.
Validation chooses speed/JAQ Pareto candidates before test. The test includes
FP16, raw quantization, the original Q-Sched baseline, and matched-step
controls for fewer-step finalists. FID uses real MJHQ benchmark reference
files (high-quality generated images) within the selected split and the
pytorch-fid 2048-dimensional Inception features. Small-sample covariance
estimates limit comparisons to this split. LPIPS is relative to the same
prompt/seed FP16 4-step outputs. Images, raw timings, hardware/compiler
metadata, CUDA traces, standalone peak memory checks, CSVs and plots are
stored with the run. The wall-clock GPU session includes preflight, calibration,
evaluation and memory checks, up to the configured exploration ceiling.

`python report.py outputs/my_run` regenerates `RESULTS.md` and the measured
Pareto plots. The previous SD3 research example remains available separately.

## Backend checks on 24–25 November 2026

The first preflight ran on physical GPU 7 for 545.3 wall-clock seconds.
At 4 steps, FP16 averaged 0.429 s and TorchAO eager W8A8 averaged 3.924 s.
At 2 steps, eager W8A8 averaged 2.035 s. The native trace links 2,888
INT8 matrix multiplies to CUDA kernels in a 4-step call. The W8A8 compiled
run failed at a single-row INT8 timestep projection. The W4A8 Marlin QQQ
candidate failed during weight wrapping because `aten.detach` was missing.
The backend gate ended this run before calibration or quality measurement.
See [the original preflight](outputs/h100_20261124/RESULTS.md).

The follow-up uses `w8a8_transformer_blocks_compile`. It applies dynamic
W8A8 only to Linear layers inside U-Net Transformer blocks. Timestep,
pooled-text and residual time projections keep FP16 at batch one.
This mixed-precision recipe has its own output directory and requires
fresh CUDA evidence and timing before calibration.

```bash
bash run.sh outputs/my_transformer_block_run --backend w8a8_transformer_blocks_compile
```

The GPU 6 run completed the backend checks and smoke set before cancellation
at the 2-step grid. Its 236 search trials were preserved. To continue from that
run, use a fresh output directory:

```bash
bash run.sh outputs/my_continuation --resume-search-from outputs/h100_20261125_transformer_blocks
```

Resume checks the experiment settings, split data, inference source and
compiler configuration before using recorded scores. It rebuilds the same
search proposal sequence and checks the parameters of every reused trial.
The continuation launched on GPU 7 writes to
`outputs/h100_20261126_resume`. Validation and test timings are measured
on that GPU. The first GPU 7 backend screening used 545.3 seconds and the
interrupted GPU 6 session used 2063.2 seconds.

GPU 7 completed all 291 trials and the 120-prompt validation before its
held-out test was interrupted by another compute process. Its validation
summary and selection are in `outputs/h100_20261126_resume`. Retry the
500-prompt test using those recorded parameters and finalists:

```bash
bash run.sh outputs/my_test_retry --resume-search-from outputs/h100_20261126_resume --reuse-validation
```

The retry replays all schedules to check them against the validation
parameters and checks the finalist list. It records validation provenance
and times the entire test set on one GPU.

### Same-step speed control

The 120-prompt validation measured 273.27 ms for two-step W8A8 and
272.21 ms with Q-Sched. Their approximately 1 ms gap is small relative to
the run-to-run timing spread. The reported 1.143× ratio compares two-step
W8A8 plus Q-Sched against four-step FP16.

The supplemental fixed-validation run pairs four-step FP16, two-step FP16,
two-step W8A8, and two-step W8A8 plus the frozen Q-Sched coefficients on
the same GPU. It reports the same-step comparison alongside the original
four-step baseline and saves separate FID, CLIPScore, JAQ and LPIPS results.

```bash
bash run_same_step_control.sh outputs/h100_20261126_test_retry outputs/my_same_step_control
```

## FP16 few-step SDXL-Turbo

This experiment runs the frozen SDXL-Turbo FP16 checkpoint with the local
trailing Euler ancestral scheduler, CFG 0 and 512×512 output. The stock
VAE performs its stability upcast. The 4/3/2/1-step defaults use
`[999,749,499,249]`, `[999,666,332]`, `[999,499]` and `[999]`.
Methods use the Q-Sched sample and epsilon coefficients. An independent
coefficient exists at both endpoints when there are two calls. The
linear and independent parameterizations therefore coincide at one and
two calls. At three calls we benchmark both parameterizations.

Run this from `examples/research_projects/qsched` with the project
environment, cached checkpoints and prepared MJHQ reference images.

```bash
bash run_fp16.sh outputs/fp16_baseline
bash run_fp16_remaining.sh outputs/fp16_baseline outputs/fp16_methods outputs/fp16_test
```

For a single foreground command that runs all three stages, use
`bash run_fp16_campaign.sh BASELINE METHODS TEST`. On a remote shell,
start it in a persistent session. A completed and audited smoke can
be reused with `--smoke-from PATH` on the same GPU. The recovery run
writes fresh validation outputs and preserves partial records in the
original directory.

The first command selects one idle H100 and evaluates four neutral
schedules on 12 smoke and 120 validation prompts. The second waits for
a completed baseline, then runs calibration and method validation,
followed by a separate 500-prompt test on that same GPU. Each output
name must be new. Individual stages can also be launched with
`bash run_fp16.sh NEW --stage methods --previous BASELINE` and
`bash run_fp16.sh NEW --stage test --previous METHODS`, with
`QSCHED_FP16_GPU` set to the baseline GPU UUID.

The 20 sDCI calibration prompts are distinct from the MJHQ partitions.
The bounded FP16 search starts at sample and epsilon coefficients of
one, uses 12 proposals per arm and reuses identical schedules. It uses
batch four to evaluate the preference objective. Searches include
two-endpoint coefficients, independent three-step coefficients,
timesteps at 1–3 calls, and joint schedules at 2–3 calls. Multistep
timetables keep the starting timestep at 999. Subsequent timesteps
must be distinct descending integers between 30 and 950. The one-step
search uses the high-noise interval 875–999. The joint search also
tests the combination of the independently found coefficients and
timetable, then refines within the same per-arm proposal count.
The optimizer maximizes mean AQ-MAP + 2×HPSv2.1 using the released
AQ-MAP and the pinned HPSv2.1 checkpoint. Trial CLIPScore and HPS
are recorded separately. The `jaq` column in benchmark CSVs is a
legacy CLIP-based diagnostic. Paper-style JAQ is in `search.jsonl`.

Validation and test use batch one and rotate the method order across
prompts and repeats. A fresh CPU generator initialized to the paired
seed provides the initial normal tensor and ancestral normals. The
solver's timeline controls their scale. CUDA synchronization brackets
complete pipeline generation, with three warmups and one untimed
UNet-count callback per configuration. Model loading, scoring and
saving occur outside the timed region. All timed calls remain in
`calls.jsonl`, including latency outliers. Peak MiB is maximum
PyTorch allocated memory. FID uses corresponding MJHQ reference
images at validation or test sample size. These small-sample FIDs
should be compared within their partition.

The validation shortlist requires improvement in at least two of
CLIPScore, HPSv2.1 and subset FID, plus a better summed rank than the
same-step baseline. It retains at most one optimized configuration per
step count. All four neutral schedules are evaluated on the held-out
partition. The manifest, final parameters and shortlist are saved
before test generation.

The output directories include configuration and source snapshots,
per-call records, trial logs, coefficients and timesteps, quality
scores and summaries, generated PNGs, paired image grids, Pareto
plots, and measured single-GPU stage duration. Baseline plus search and
method validation share the three-hour screening ceiling. The
remaining stages are gated on the prior stage's successful completion.
The launcher audits the paired calls, metrics, image checksums and
FID features. Each `paired_audit.json` includes prompt-paired bootstrap
intervals for speedup and quality deltas.

The method and test stages can use NVIDIA's Python NVML binding to query
running compute processes directly before and after each timed generation.
They verify the NVML process list against `nvidia-smi` at startup. The
existing command-line check is used when the binding is unavailable.

```bash
source ../quant_error_compensation/env.sh
python -m pip install --no-deps --target "$QEC_WORKSPACE_DIR/cache/qsched-official-deps" nvidia-ml-py==12.575.51
```

After a validation interruption, `--calibration-from PRIOR_METHODS`
reuses the audited complete search and reruns all validation controls
and candidates together. A compatible idle H100 can be selected with
`QSCHED_FP16_GPU`. After a test interruption, pass
`--test-from PRIOR_TEST` along with the original `--previous METHODS`
and the same GPU. Complete paired prompts and their pixel checksums
are preserved in the new test output. Timing records from an incomplete
prompt remain in the original run.

If held-out generation finished and scoring was interrupted, run the
scoring-only recovery on an idle H100. It verifies all saved pixels and
paired records against the frozen shortlist, then computes the quality
metrics and reports the original latency records in a new directory.

```bash
source ../quant_error_compensation/env.sh
export PYTHONPATH="$PWD/../quant_error_compensation:$QEC_WORKSPACE_DIR/cache/qsched-official-deps:$QEC_WORKSPACE_DIR/references/Q-Refine:${PYTHONPATH:-}"
# Set CUDA_VISIBLE_DEVICES to the UUID of one idle H100.
python -u fp16_finalize.py --generation outputs/fp16_test --output outputs/fp16_final
```

The final report identifies the generation and scoring devices
separately. No new generation is timed during this recovery.
