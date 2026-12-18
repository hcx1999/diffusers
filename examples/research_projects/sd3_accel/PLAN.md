# SD3 Medium staged experiment

- Verify the pinned local model, official SD3 scheduler and cache interfaces. Prepare non-overlapping data and exact MJHQ reference images from the local assets.
- Run paired stock Eager and Compiled smoke tests, profile the warmed baseline, then apply the 15-minute probe budget to BS1/BS2 and official interfaces. Write explicit evidence or failure reasons before using results to choose methods.
- Establish stock step and shift baselines, screening shift locally before 120-prompt validation. Compare CFG, caching and scheduling candidates with matched-start and matched-latency controls. Freeze only supported Pareto contenders.
- Run the 500-prompt evaluation after freezing. Keep timed records independent of scoring and record both references, bootstrap estimates, execution counts and anomalous samples.
- Keep each experiment on one idle H100. Stop measuring on competition or unexplained compilation and preserve all prior outputs. Use earlier directories read-only.
