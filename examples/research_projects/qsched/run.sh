#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../quant_error_compensation/env.sh
export PYTHONPATH="$PWD/../quant_error_compensation:${PYTHONPATH:-}"
output="${1:?Usage: bash run.sh NEW_OUTPUT_DIRECTORY [experiment args]}"
shift
if [[ "$output" != /* ]]; then output="$PWD/$output"; fi
if [[ -e "$output" ]]; then printf 'Output already exists: %s\n' "$output" >&2; exit 2; fi
# Prefer the previously used H100 when idle, otherwise choose one idle H100.
while true; do
    busy="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)"
    while IFS=, read -r index uuid name memory util; do
        uuid="${uuid//[[:space:]]/}"
        if [[ "$name" == *H100* && "$memory" -lt 256 && "$util" -eq 0 && "$busy" != *"$uuid"* ]]; then
            export CUDA_VISIBLE_DEVICES="$uuid"
            printf 'Using physical GPU %s (%s)\n' "$index" "$uuid"
            exec python -u experiment.py --output "$output" "$@"
        fi
    done < <(nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits | sort -t, -k1,1nr)
    printf '%s waiting for one idle H100\n' "$(date -u +%FT%TZ)"
    sleep 20
done
