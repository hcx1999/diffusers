#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
phase0="${1:?Provide the completed Phase 0 directory}"
checkpoint="${2:?Provide an interrupted Phase 1 directory}"
prefix="${3:?Provide a new output prefix}"
export SD3_ACCEL_USE_GPU7=1 SD3_ACCEL_WAIT=1
export SD3_ACCEL_GPU
SD3_ACCEL_GPU="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["cuda_visible_devices"])' "$phase0/environment.json")"
attempt=1
while true; do
    output="${prefix}_attempt${attempt}"
    if [[ -e "$output" ]]; then
        printf 'Output already exists: %s\n' "$output" >&2
        exit 2
    fi
    if bash run.sh stock --phase0 "$phase0" --phase0-5 "$phase0" \
        --resume-validation-from "$checkpoint" --output "$output" --budget-seconds 3600; then
        exit 0
    else
        result=$?
    fi
    if [[ "$result" != 75 ]]; then exit "$result"; fi
    if [[ -s "$output/validation120/calls.jsonl" ]]; then checkpoint="$output"; fi
    printf '%s GPU contention ended attempt %s. Returning to the GPU 7 queue.\n' "$(date -u +%FT%TZ)" "$attempt"
    attempt=$((attempt + 1))
done
