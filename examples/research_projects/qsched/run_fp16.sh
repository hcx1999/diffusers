#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../quant_error_compensation/env.sh
export PYTHONPATH="$PWD/../quant_error_compensation:$QEC_WORKSPACE_DIR/cache/qsched-official-deps:$QEC_WORKSPACE_DIR/references/Q-Refine:${PYTHONPATH:-}"
output="${1:?Usage: bash run_fp16.sh NEW_OUTPUT [fp16_fewstep.py options]}"
shift
if [[ -e "$output" ]]; then printf 'Output already exists: %s\n' "$output" >&2; exit 2; fi
while true; do
    busy="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)"
    while IFS=, read -r uuid name memory util; do
        uuid="${uuid//[[:space:]]/}"
        if [[ -n "${QSCHED_FP16_GPU:-}" && "$uuid" != "$QSCHED_FP16_GPU" ]]; then continue; fi
        if [[ "$name" == *H100* && "$memory" -lt 256 && "$util" -eq 0 && "$busy" != *"$uuid"* ]]; then
            export CUDA_VISIBLE_DEVICES="$uuid"
            printf 'Using %s\n' "$uuid"
            exec python -u fp16_fewstep.py --output "$output" "$@"
        fi
    done < <(nvidia-smi --query-gpu=uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits)
    printf '%s waiting for one idle H100\n' "$(date -u +%FT%TZ)"
    sleep 20
done
