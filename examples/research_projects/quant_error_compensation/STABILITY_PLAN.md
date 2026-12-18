# FP8 stability validation implementation plan

**Goal:** Check the user's project threshold of at least 5% lower full-pipeline
mean latency in each of three fresh Python processes, without profiling or a
full 400-case rerun.

**Spec:** User request dated 2026-11-18 in this conversation. The experimental
choices below are implementation defaults, fixed before looking at results.

**Architecture:** Each process holds independently loaded A/B pipelines on the
same H100 and measures 100 matched pairs. Use the first 100 prompts in the
existing formal manifest, seed 42, batch 1; never calibration prompts. Shuffle
pair order independently per process, with exactly 50 AB and 50 BA pairs.
Both models stay resident to permit prompt-level counterbalancing; memory
measurements therefore describe combined residency, not standalone peaks.

**Constraints:** GPU 6 only (user override after GPU5 became occupied); 1024x1024, 28 steps, guidance 7, pinned SD3 Medium,
FP16 versus official TorchAO FP8; compile mode default/fullgraph false for both.
Keep downloads, loads, warmups, hashing, PNG/JSON writing and GPU queries outside
timing. Time the complete pipeline through PIL return with CUDA synchronization.
No profiler, compensation, altered scheduler, or quality reevaluation.

**Acceptance:** Every valid process must have A/B mean latency reduction >=0.05
(equivalently A_mean/B_mean >=1/0.95). This is our project gate, not a course rule.
Report medians/p95, std, all raw calls and tails (>5s, >10s, >3x group median);
retain all slow calls in the primary means. Require matching runtime compiler
configuration, no timed compiler counter changes and no observed GPU competitor.
Do not declare a pass for partial, mismatched or contaminated runs.

**Review focus:** Missing/duplicate pairs; fixed order bias; config file versus
actual compiler mismatch; timed recompilation; outlier filtering hiding failures.

- [x] Add pure schedule/summary helpers and tests: balanced random ordering,
  reproducibility, complete pairing, exact 5% boundary, tails retained, and
  compiler/config failures. Run RED then GREEN.
- [x] Add stability.py reusing backend loader/call arguments and compiler
  counters; capture the compiled wrapper's actual Inductor config, precision
  flags, quantized inventory, scheduler signature, source/environment hashes,
  PID and warmup/compile counts. Monitor one GPU and retain failed attempts.
- [x] Add serial launcher and CPU report aggregation; validate scripts and all
  research-project tests. Run three fresh processes sequentially.
- [x] Audit raw records/config equivalence, report round and order statistics,
  document commands/files/limitations, and review before final claims.

Progress and decisions are recorded here. No commits or pushes are needed.

Implementation review identified two validity gaps, fixed before the first GPU
run: require positive unique_graphs deltas for both warmups and no unimplemented
fallback; enable fail_on_recompile_limit_hit for both groups. Missing/error GPU
telemetry invalidates an attempt. Red/green helper tests and the full research
suite passed (47 tests). No profiling was added. First round started at PID
2946025. Managed launcher session: 99498; root log stability-20261118.log.

Round1 complete: mean latency reduction 7.9418%, 100/100 pairs FP8 faster.
Round2 attempt1 was invalidated by a second compute process detected after
timed call171 (pair86). All observations remain saved. The launcher is waiting
for GPU5 to become idle before retrying with a fresh process and the same
predeclared schedule; no switch to another GPU. Root script
finish-stability-20261118.sh (managed session86980) waits for all three clean
rounds, then audits and renders the report automatically. Current status is
STABILITY_STATUS.md; cross-process acceptance is still pending.

User override: move to idle GPU6, UUID GPU-a99f36c4-757c-90fc-2964-72493f2e0e42.
Stopped only our two GPU5 waiting scripts; old data remain unchanged, old status
is cancelled_gpu5_migration. Restart all three rounds on GPU6 in a fresh output
directory outputs/stability_gpu6_20261118. Never mix GPU5 and GPU6 rounds in the
acceptance summary. Managed run session54992, first PID2979356; finalizer
session37678 uses finish-stability-gpu6-20261118.sh. No inference source or
compile setting changed; the report now derives its GPU label from metadata.

All three clean rounds and final audit completed. See STABILITY_RESULTS.md; contaminated attempts remain retained.
