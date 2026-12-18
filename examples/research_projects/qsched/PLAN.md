# Q-Sched experiment plan

1. Pin SDXL-Turbo fp16, official sDCI prompts and MJHQ metadata. Implement the
   official Euler ancestral update through a local scheduler subclass. Check
   neutral and non-neutral updates against the released implementation.
2. Gate quantization with a separate native CUDA trace and paired, synchronized
   complete-generation measurements. Try eager W8A8, then compiled if needed.
3. Use the paper's CLIP-based JAQ variant with a common pinned ViT-L/14,
   calibration-only search, validation-only selection and held-out test.
   First run A/B/C on 12 prompts. Use the same search budget for endpoint
   continuation and independent steps. Compare timestep-only and joint search.
   Refit endpoint and joint schedules for two and three steps.
4. Score and time all variants on validation, choose the non-dominated subset
   before running test, and save the measured speed-quality frontier. Record
   GPU wall time and stop within the 20-hour exploration ceiling.

Primary sources: PMLR v306/frumkin26a, official commit
1bff558a7332430848331b854af78003018c4e33. Details and differences are in README.
