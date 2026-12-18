# FP16 few-step experiments

- Stop the W4A8 job and archive its existing grid, metadata and logs.
- Run 12-prompt smoke and 120-prompt validation for neutral FP16 1–4 steps.
- On the separate 20 sDCI prompts, compare bounded endpoint coefficients,
  independent coefficients, legal times and joint optimization. Use the
  paper's preference JAQ with per-trial CLIP/HPS diagnostics, seeded common
  random numbers, and identical evaluation budgets per arm at each step count.
- Measure candidates on the same 120 validation prompts. Select from measured
  latency, HPS/CLIP, and small-sample FID. Compare each method to neutral FP16
  at the same step count. Freeze finalists before accessing the 500 test cases.
- Run test and audit RNG seeds, reference sets, model calls, runtime, peak memory,
  raw latencies, FID inputs, saved PNGs, and relative improvements.
- All groups use one SDXL-Turbo pipeline and eager FP16 UNet/text encoders
  with upstream VAE numerical upcast. Benchmark batch one with paired order.
  Use existing 3 GPU-hour initial cap and a separate final evaluation budget.
