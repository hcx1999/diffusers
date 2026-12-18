#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
out="${1:?Provide an experiment output directory}"
mkdir -p -- "$out"
export SD3_ACCEL_WAIT=1 SD3_ACCEL_POLL_SECONDS=5
for method in cutoff first_block_cache taylorseer; do
    attempt=1
    while true; do
        target="$out/$method"
        if ((attempt > 1)); then target="${target}_attempt${attempt}"; fi
        result="$target/metadata.json"
        if [[ -s "$result" ]]; then
            prior="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$result")"
            if [[ "$prior" != interrupted && "$prior" != running ]]; then break; fi
        else
            if bash run.sh search --phase probe --method "$method" --output "$target" --budget-seconds 300; then
                break
            else
                status=$?
            fi
            printf '%s probe %s ended with code %s.\n' "$(date -u +%FT%TZ)" "$method" "$status"
            if [[ "$status" != 75 ]]; then break; fi
        fi
        attempt=$((attempt + 1))
    done
    printf '%s\n' "$target" > "$out/${method}_result_path.txt"
done
evaluation="$out/${SD3_ACCEL_EVAL_SUBDIR:-evaluation}"
smoke_args=()
if [[ -n "${SD3_ACCEL_SMOKE_FROM:-}" ]]; then
    smoke_args=(--smoke-from "$SD3_ACCEL_SMOKE_FROM")
fi
while true; do
    env="$evaluation/stage_inputs.json"
    if [[ -s "$env" ]]; then
        export SD3_ACCEL_GPU
        SD3_ACCEL_GPU="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["gpu_uuid"])' "$env")"
    fi
    if bash run.sh search --phase screen --probe-root "$out" --output "$evaluation" --budget-seconds 3600 "${smoke_args[@]}"; then
        exit 0
    else
        status=$?
    fi
    if [[ "$status" != 75 ]]; then exit "$status"; fi
    printf '%s GPU contention. Paired PNG and latency checkpoints retained.\n' "$(date -u +%FT%TZ)"
done
