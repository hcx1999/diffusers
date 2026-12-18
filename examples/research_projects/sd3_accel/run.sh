#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../quant_error_compensation/env.sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/../qsched:$PWD/../quant_error_compensation:$QEC_WORKSPACE_DIR/cache/qsched-official-deps:$QEC_WORKSPACE_DIR/references/Q-Refine:${PYTHONPATH:-}"
cache="$PWD/outputs/compiler_cache"
mkdir -p "$cache"
if [[ ! -d "$cache/inductor" ]]; then
    cp -a --reflink=auto "$QEC_WORKSPACE_DIR/cache/inductor" "$cache/inductor"
fi
if [[ ! -d "$cache/triton" ]]; then
    cp -a --reflink=auto "$QEC_WORKSPACE_DIR/cache/triton" "$cache/triton"
fi
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export TRITON_CACHE_DIR="$cache/triton"
export TORCH_EXTENSIONS_DIR="$cache/torch_extensions"
if [[ "${1:-}" == inventory ]]; then
    export CUDA_VISIBLE_DEVICES=
    exec python -u phase0.py --inventory
fi
entry=phase0.py
if [[ "${1:-}" == stock ]]; then
    entry=phase1_stock.py
    shift
elif [[ "${1:-}" == accel ]]; then
    entry=p0_sd3.py
    shift
elif [[ "${1:-}" == search ]]; then
    entry=accel_search.py
    shift
elif [[ "${1:-}" == fbc ]]; then
    entry=fbc_rescue.py
    shift
elif [[ "${1:-}" == heldout ]]; then
    entry=heldout500.py
    shift
fi
gpu_ids=0,1,2
if [[ "${SD3_ACCEL_ANY_GPU:-0}" == 1 ]]; then
    gpu_ids="$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits | paste -sd, -)"
elif [[ "${SD3_ACCEL_USE_GPU7:-0}" == 1 ]]; then
    gpu_ids=7
fi
while true; do
    active="$(nvidia-smi --id="$gpu_ids" --query-compute-apps=gpu_uuid --format=csv,noheader)"
    matched=0
    while IFS=, read -r index uuid name memory util; do
        index="${index//[[:space:]]/}"
        if [[ ",$gpu_ids," != *",$index,"* ]]; then continue; fi
        uuid="${uuid//[[:space:]]/}"
        if [[ -n "${SD3_ACCEL_GPU:-}" && "$uuid" != "$SD3_ACCEL_GPU" ]]; then continue; fi
        matched=1
        if [[ "$name" == *"H100 80GB"* && "$memory" -lt 256 && "$util" -eq 0 && "$active" != *"$uuid"* ]]; then
            export CUDA_VISIBLE_DEVICES="$uuid"
            printf 'Using physical GPU %s (%s)\n' "$index" "$uuid"
            exec python -u "$entry" "$@"
        fi
    done < <(nvidia-smi --id="$gpu_ids" --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits)
    if [[ -n "${SD3_ACCEL_GPU:-}" && "$matched" == 0 ]]; then
        printf 'Requested GPU is outside physical GPU set %s: %s\n' "$gpu_ids" "$SD3_ACCEL_GPU" >&2
        exit 64
    fi
    if [[ "${SD3_ACCEL_WAIT:-0}" != 1 ]]; then
        printf 'No idle H100 80GB in physical GPU set %s\n' "$gpu_ids" >&2
        exit 75
    fi
    printf '%s waiting for one idle H100 in physical GPU set %s\n' "$(date -u +%FT%TZ)" "$gpu_ids"
    sleep "${SD3_ACCEL_POLL_SECONDS:-30}"
done
