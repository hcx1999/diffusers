#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../quant_error_compensation/env.sh
export PYTHONPATH="$PWD/../quant_error_compensation:${PYTHONPATH:-}"
dest="${1:?Usage: bash run_official_baseline.sh NEW_RUN_DIR [official_baseline args]}"
shift
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
trial=1
while true; do
    busy="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)"
    uuid=""
    while IFS=, read -r candidate name memory util; do
        candidate="${candidate//[[:space:]]/}"
        if [[ "$name" == *H100* && "$memory" -lt 256 && "$util" -eq 0 && "$busy" != *"$candidate"* ]]; then
            uuid="$candidate"
            break
        fi
    done < <(nvidia-smi --query-gpu=uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits)
    if [[ -z "$uuid" ]]; then
        printf '%s waiting for one idle H100\n' "$(date -u +%FT%TZ)"
        sleep 20
        continue
    fi
    printf '%s attempt %s on %s\n' "$(date -u +%FT%TZ)" "$trial" "$uuid"
    if CUDA_VISIBLE_DEVICES="$uuid" python -u official_baseline.py --output "$dest/attempt$trial" "$@"; then
        break
    else
        code=$?
        if [[ "$code" != 75 ]]; then exit "$code"; fi
        trial=$((trial+1))
        sleep 20
    fi
done
