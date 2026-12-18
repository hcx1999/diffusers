# SD3 FP8 performance diagnosis

Goal: execute the user's three small experiments without rerunning the formal set
or inventing compensation methods. Keep SD3, FP16 reference, genuine TorchAO FP8,
1024x1024, 28 steps, guidance 7, the same compiler settings and one physical H100.

Approach: reuse backend.load_pipeline. Time ordinary complete pipeline calls for
batch sizes 1/2/4 (2 warmups, 3 repeats), using four fixed calibration prompts and
fresh per-image CPU generators. Report batch latency, amortized seconds/image,
images/second, and matched-batch FP8 speedup separately. Batch throughput is not
single-request latency.

Measure text encoding, cached-embedding denoising loop, and VAE decode through
their existing APIs, with synchronization outside each probe. Use a separate
native profiler call to attribute Transformer kernels across all 28 steps and
text/VAE kernels. Temporary annotations only wrap encode_prompt and vae.decode
in that untimed pass; do not hook or replace the compiled Transformer.

Replay only ten historic >5s requests plus two normal neighboring controls in
their recorded order. Observe wall/CPU time, CUDA stream span (not pure kernel
busy time), GC duration, major/minor page faults, allocator peaks, Dynamo counter
deltas, and GPU telemetry. An inability to reproduce cannot establish the cause
of past stalls. No assertion that the bottleneck is outside the Transformer.

Files: diagnostic_protocol.py (pure data selection, statistics and trace
attribution), diagnose.py (small probes and observability), diagnose.sh (serial
single-GPU launcher), tests/test_diagnostics.py, PERFORMANCE_DIAGNOSIS.md.
Existing benchmark results and core Pipeline/Scheduler files remain untouched.

- [x] Test replay selection, correct batch statistics and native trace attribution.
- [x] Implement small diagnostics with fixed workload and GPU contention guard.
- [x] Run A/B sequentially on GPU 5; save all raw observations and native traces.
- [x] Reconcile forensic evidence with the new observations, without causal guesses.
- [x] Review and report component costs, tail findings and batch results.

Completed 2026-11-18. A bounded supplementary before/after profiling control
also completed (three timed calls on each side per group). CPU annotation
double-counting was corrected offline with a regression test; raw traces and
inference timings were preserved. See PERFORMANCE_DIAGNOSIS.md and
outputs/perf_diagnosis_20261118 for data, source snapshots and caveats.

Stop condition: if these bounded probes show no reproducible end-to-end gain,
do not build C/D on this configuration. Report that outcome; a move to fewer
sampling steps requires a separate research design, not automatic implementation.

References to verify: NVIDIA Transformer Engine performance considerations and
sayakpaul/diffusers-torchao. Their architectures, BF16 baselines, scaling recipes
and fusion/compilation options differ from this FP16 SD3 experiment.
