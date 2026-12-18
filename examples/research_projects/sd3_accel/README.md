# SD3 Medium training-free inference acceleration

This study uses the cached SD3 Medium revision in [config.json](config.json) and
the local Diffusers checkout. Project artifacts and writable compiler caches
live here. Historical [SD3](../quant_error_compensation/) and
[SDXL-Turbo](../qsched/) assets are read-only inputs.

## Phase 0 and Phase 0.5

The baseline uses 1024×1024, seed 42, CFG 7, 28 steps and the checkpoint's
FlowMatchEulerDiscreteScheduler. Compiled denotes SD3 Transformer
`compile(mode="default", fullgraph=False)`. The model and environment are
pinned in [environment.json](environment.json). The top-level environment
record labels CPU inventory separately from the GPU records of individual runs.

The [manifest](dataset_manifest.json) includes 48 sDCI calibration prompts
and 12/120/500 MJHQ smoke/validation/test prompts. Prior reserved and generated
SDXL-Turbo prompts are excluded. Matching reference JPEGs come from the
existing vetted assets. The preparation writes checksums and provenance.

```bash
cd examples/research_projects/sd3_accel
bash run.sh inventory
SD3_ACCEL_WAIT=1 bash run.sh --output outputs/phase0_new
```

The default launcher scans physical GPUs 0, 1, and 2 and takes the first idle
H100 with no compute processes. Set `SD3_ACCEL_USE_GPU7=1` for a run
explicitly authorized to use physical GPU 7. This mode only scans GPU 7. The Python worker rechecks occupancy before creating a CUDA context.
Once it establishes its own NVML process ID, each timed operation is checked
for competition. The worker writes partial results in the selected new output
directory as it progresses. The stock baseline and the interface probe have
separate 30- and 15-minute GPU budgets.

The experiment records synchronous wall latency and scoped CUDA stream elapsed
time separately. Stream events include device gaps inside the annotated
intervals. The profiling residual uses the same stream clock as its components.
All primary speed comparisons use end-to-end wall-clock latency.

An interrupted probe can be continued with a completed baseline on the same
GPU by setting `SD3_ACCEL_GPU` to that run's GPU UUID.

```bash
SD3_ACCEL_WAIT=1 bash run.sh --stage probes --baseline-from outputs/phase0_new --output outputs/probes_new
```

User-facing decisions compare stock Eager, stock Compiled and matched-step
or matched-latency controls. Static source checks are separated from
actual counts, timings and generated outputs in the probe report.

## Stock step and shift controls

After the baseline and probe finish, the Phase 1 launcher pins the same H100.
It scores a small calibration subset first and evaluates the best eligible
nonneutral shift again on all 48 calibration prompts. The nine default step
counts and selected shift candidates are measured together on the independent
120-prompt set. See [preflight evidence](PREFLIGHT.md) for the current CPU scope.

```bash
SD3_ACCEL_GPU=GPU_UUID SD3_ACCEL_WAIT=1 bash run.sh stock \
  --phase0 outputs/phase0_new --phase0-5 outputs/phase0_new \
  --output outputs/phase1_new --budget-seconds 3600
```

## 20-step CFG and cache pilots

The queue runs the P0 screen first on eight fixed sDCI calibration prompts,
then screens TaylorSeer on the same prompts. Each screen measures its own
20-step compiled stock reference. P0 also measures a 20-step eager stock
reference to interpret cache results. Every 20-step candidate uses shift 4.
The cutoff retains 10, 12 or 14 full CFG steps. Direction reuse tests refresh
intervals of 2, 3 or 4 after a four-step full prefix and keeps the last step
full. The actual conditional and unconditional batch counts are saved.

The SD3 FirstBlockCache adapter preserves the official residual criterion.
Its tail hook handles the missing final text state. FBC and TaylorSeer pilots
run eagerly and compare absolute latency against the compiled stock reference.
Separate untimed passes observe actual FF and Q projections. GPU competition
requeues the same experiment and retains complete PNG/measurement checkpoints.

The coarse screen promotes at most one variant per family if it is at least
3% faster than the 20-step compiled reference and within 0.5 CLIP points and
3% relative HPS. It then evaluates the promotions with 28-step and 20-step
compiled controls and the closest stock reduced-step control on the 120
validation prompts. Combination and FP8 decisions use these measured results.

```bash
bash run_accel_pilots.sh outputs/phase1_stock_20261202_gpu7_queued_attempt8 outputs/accel20_new
```

## Validation-only follow-up

```bash
SD3_ACCEL_ANY_GPU=1 bash run_accel_search.sh outputs/new_validation_search
```

Run one H100 at a time. Independent compatibility probes can use another idle
H100 when a card is occupied. The paired smoke and validation run pins its
original device even across contention retries. The search reads the 12
MJHQ smoke cases and 120 validation cases. The held-out stage requires a
separate experiment.

- Each compiled compatibility probe uses two fixed smoke prompts and a
  five-minute process budget. It records warmed device shapes, latency and
  compiler counts. A probe interrupted by GPU contention is retried privately.
- Follow-up uses 14/16/18 steps at shift 3 and 20 at shift 4. It benchmarks
  tail cutoff, periodic and late guidance reuse, and eligible cache variants.
  Cache state restarts when the physical batch changes. If cached methods are
  dropped by the compiled probes, the fallback uses actual sigma differences
  and protects the first three and last two denoising steps.
- All smoke and validation calls use saved, resumable PNG and timing
  checkpoints. A nonbaseline candidate that still recompiles after warming
  is ineligible. The same-device validation controls include 28, 20, 16,
  14, 12, 10 and 8 steps. The reported fixed overall reference is
  1388.119 ms. Matched-step comparisons use the new measured controls.
- Outputs include `smoke_summary.csv`, `validation_selection.json`,
  `validation_summary.csv`, `matched_controls.json` and `RESULTS.md`.

### FirstBlockCache rescue

The static backend compiles the embedding and first block together, then
compiles the remaining blocks as a second graph. A Python branch compares
first-block residuals and reuses the cached tail residual on a hit. The eager
backend uses the Diffusers FBC hooks with the SD3 tail adapter. Each image
starts with an empty cache, and a CFG batch-shape change clears it again.

```bash
export SD3_ACCEL_ANY_GPU=1 SD3_ACCEL_GPU="$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)"
bash run.sh fbc --phase probe --backend static_fbc --output outputs/static_probe_new --budget 600
bash run.sh fbc --phase probe --backend eager_fbc --output outputs/eager_probe_new --budget 330
bash run.sh fbc --phase smoke --backend eager_fbc --output outputs/fbc_smoke_new --budget 3600
bash run.sh fbc --phase validation --backend eager_fbc --source outputs/fbc_smoke_new \
  --output outputs/fbc_validation_new --budget 3600
```

Choose an idle H100 and set its UUID before running. Use the backend that
passes the timed probe. The 12-prompt Smoke screen checks the 28-step and
20-step FBC variants and 20-step FBC with CFG cutoff. It requires actual cache
hits, at least 3% lower latency than the same-step compiled control, at most
2.5% relative HPS loss, and at most 0.3 CLIPScore loss versus 28 steps.
Validation runs only the frozen Smoke selections and their compiled controls.
Each stage records raw calls, branch sizes, cache hits and image hashes.

The GPU 4 run also screened against the closest measured direct-reduction
controls. Its matching policy is in `validation_screen_policy.json` and the
frozen settings are in `validation_plan/selection.json`, both under
`outputs/fbc_rescue_gpu4_static/`. Replay those settings on the 120 prompts with:

```bash
bash run.sh fbc --phase validation --backend static_fbc \
  --source outputs/fbc_rescue_gpu4_static/validation_plan \
  --output outputs/fbc_static_replay_new --budget 2700
```

### Frozen 500-prompt held-out test

```bash
SD3_ACCEL_GPU="$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)" \
  bash run_heldout500.sh outputs/heldout500_replay
```

The launcher records the six frozen methods, runs two separately shuffled
timing repeats per prompt and stores repeat zero's image for quality scoring.
It checks physical GPU exclusivity and resumes saved calls on the original
device after contention. Use a fresh output path for a separate experiment.
`summary.csv`, `paired_bootstrap.json`, `pareto_frontier.png` and
`qualitative_grid.png` are exported after the quality stage. The latency audit
preserves tail records and the per-image repeat agreement counts.
