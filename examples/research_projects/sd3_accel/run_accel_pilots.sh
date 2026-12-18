#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
phase1="${1:?Provide the completed Phase 1 directory}"
output="${2:?Provide the P0/P1 experiment directory}"
export SD3_ACCEL_USE_GPU7=1 SD3_ACCEL_WAIT=1 SD3_ACCEL_GPU
SD3_ACCEL_GPU="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["cuda_visible_devices"])' "$phase1/environment.json")"
while true; do
    if bash run.sh accel --phase1 "$phase1" --output "$output"; then
        exit 0
    else
        status=$?
    fi
    if [[ "$status" != 75 ]]; then exit "$status"; fi
    printf '%s GPU competition interrupted the pilot. Back to the GPU 7 queue.\n' "$(date -u +%FT%TZ)"
done
