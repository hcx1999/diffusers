# Quality evaluation plan

User request: calculate CLIPScore and paired LPIPS for the accelerated SD3
configuration on GPU6. Use the same 100 formal prompts and seed42 as the
stability experiment, 1024x1024, 28 steps, guidance7, compile default/fullgraph
false. No profiler, compensation, extra independent timing repetitions or
400-case rerun.

Only six image pairs were retained by the stability runs. A hash search across
all archived records found all round1 FP16 outputs and all round2/3 FP8 outputs,
but no complete same-round 100-pair image set. Do not splice different rounds
into a purported same-round quality result. Generate one new 100-pair set and
save all images, then evaluate in a separate process on GPU6.

- [x] Add an opt-in --save-all-images switch to stability.py (default unchanged).
- [x] Extract the existing metric computation into quality_metrics.py for reuse;
  keep the original CLIP ViT-L/14 revision32bd64288804d66eefd0ccbe215aa642df71cc41
  and LPIPS AlexNet v0.1, native1024 RGB[-1,1]. Test pair completeness, prompt,
  size and pixel-hash validation before loading metric models.
- [x] Add evaluate_quality.py for the paired-run schema, per-pair CSV, aggregate
  statistics, source/weights/environment provenance and comparison images.
- [x] Run generation and evaluation serially on GPU6, validate all100 pairs,
  compare their hashes to archived stability rounds and report actual values.

Metric model loading and scoring are outside generation timing. New generation
latencies are auxiliary observations only; retain the previously reported
three-process speed results unchanged. No commits or pushes.

Pair validation tests were written first (RED: missing quality_metrics module),
then passed with the implementation. Full research suite:54 passed. Read-only
review found no important metric/pairing/provenance defects. Managed GPU6 run:
session64808, output outputs/quality_gpu6_20261118, generation then evaluation
serially. Metric evaluation uses the cached pinned CLIP revision and existing
AlexNet/LPIPS checkpoints; there are no new dependencies.

Completed: 100 pairs,200 original PNGs,100 comparison panels; all image hashes,
source snapshots, metric-row completeness and CSV mean/std checked. Images
exactly match stability rounds2/3 for both groups. CLIP A28.379728/B27.590923,
paired LPIPS0.648657. Quality collection auxiliary speedup1.032362x (3.13%
lower latency), below the project gate; cause not diagnosed. All timings are
preserved separately, with an explicit report note and auxiliary JSON. No
inference or metric process remains. See completion_audit.json in the run.
