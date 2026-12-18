#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../quant_error_compensation/env.sh
export PYTHONPATH="$PWD/../quant_error_compensation:$QEC_WORKSPACE_DIR/cache/qsched-official-deps:$QEC_WORKSPACE_DIR/references/Q-Refine:${PYTHONPATH:-}"
pilot="${1:?Usage: bash run_paper_w4a8_grid.sh PILOT_DIR NEW_GRID_DIR REMAINING_GPU_HOURS}"
out="${2:?Specify a new output directory}"
budget="${3:?Specify the remaining calibration budget in GPU hours}"
if [[ -e "$out" ]]; then printf 'Output already exists: %s\n' "$out" >&2; exit 2; fi
while true; do
    status="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["status"])' "$pilot/metadata.json")"
    case "$status" in
        complete) break ;;
        failed|cancelled) printf 'Pilot ended with %s\n' "$status"; exit 1 ;;
    esac
    sleep 15
done
uuid="$(python - "$pilot" "$budget" <<'PY'
import json, statistics, sys
from pathlib import Path
p = Path(sys.argv[1])
budget = float(sys.argv[2])
rows = [json.loads(line) for line in (p/'grid.jsonl').read_text().splitlines()]
metadata = json.loads((p/'metadata.json').read_text())
estimate = statistics.median(r['wall_s'] for r in rows) * 2500 / 3600
if estimate > budget:
    raise SystemExit(f'Estimated {estimate:.2f} GPU hours exceeds the remaining {budget:.2f} hours')
print(f'50x50 estimated GPU hours {estimate:.2f}, allowed {budget:.2f}', file=sys.stderr)
print(metadata['gpu_uuid'])
PY
)"
export CUDA_VISIBLE_DEVICES="$uuid"
extra=()
while true; do
    while [[ -n "$(nvidia-smi --id="$uuid" --query-compute-apps=pid --format=csv,noheader)" ]]; do
        printf '%s waiting for %s\n' "$(date -u +%FT%TZ)" "$uuid"
        sleep 20
    done
    if python -u calibrate_official_w4a8.py --grid 50 --calibration-count 20 --gpu-budget-hours "$budget" --output "$out" "${extra[@]}"; then
        exit 0
    else
        code=$?
        if [[ "$code" != 75 ]]; then exit "$code"; fi
        extra=(--resume)
    fi
done
