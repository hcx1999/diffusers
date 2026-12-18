#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
out="${1:?Provide a held-out output directory under outputs/}"
mkdir -p -- "$out"
scratch_args=()
if [[ -n "${2:-}" ]]; then
    scratch_args=(--scratch "$2")
fi
export SD3_ACCEL_ANY_GPU=1 SD3_ACCEL_WAIT=1
export SD3_ACCEL_POLL_SECONDS="${SD3_ACCEL_POLL_SECONDS:-15}"

while true; do
    if [[ -s "$out/environment.json" ]]; then
        pinned_gpu="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["cuda_visible_devices"])' "$out/environment.json")"
        if [[ -n "${SD3_ACCEL_GPU:-}" && "$SD3_ACCEL_GPU" != "$pinned_gpu" ]]; then
            printf 'The existing run is tied to %s\n' "$pinned_gpu" >&2
            exit 64
        fi
        export SD3_ACCEL_GPU="$pinned_gpu"
    fi
    if bash run.sh heldout --output "$out" "${scratch_args[@]}"; then
        break
    else
        status=$?
    fi
    if [[ "$status" != 75 ]]; then exit "$status"; fi
    printf '%s GPU contention, resuming from the existing checkpoints\n' "$(date -u +%FT%TZ)"
done

source ../quant_error_compensation/env.sh
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
exec python -u heldout500_report.py "$out" "${scratch_args[@]}"
