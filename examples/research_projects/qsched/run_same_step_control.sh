#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../quant_error_compensation/env.sh
export PYTHONPATH="$PWD/../quant_error_compensation:${PYTHONPATH:-}"
source_run="${1:?Usage: bash run_same_step_control.sh SOURCE_RUN NEW_OUTPUT}"
output="${2:?Specify a fresh output directory}"
if [[ -e "$output" ]]; then printf 'Output already exists: %s\n' "$output" >&2; exit 2; fi
uuid="$(python -c 'import json,sys; from pathlib import Path; print(json.loads((Path(sys.argv[1])/"metadata.json").read_text())["gpu_uuid"])' "$source_run")"
export CUDA_VISIBLE_DEVICES="$uuid"
while true; do
    pids="$(nvidia-smi --id="$uuid" --query-compute-apps=pid --format=csv,noheader)"
    if [[ -z "$pids" ]]; then break; fi
    printf '%s waiting for %s to become idle\n' "$(date -u +%FT%TZ)" "$uuid"
    sleep 20
done
exec python -u same_step_control.py --source "$source_run" --output "$output"
