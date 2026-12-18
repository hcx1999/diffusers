#!/usr/bin/env bash
set -euo pipefail
QEC_DIAG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$QEC_DIAG_DIR/env.sh"
cd "$QEC_DIAG_DIR"
QEC_DIAG_OUTPUT="${1:?Usage: bash diagnose.sh NEW_output_directory}"
mkdir -p "$(dirname -- "$QEC_DIAG_OUTPUT")"
mkdir "$QEC_DIAG_OUTPUT"
for QEC_DIAG_GROUP in A B; do
    while true; do
        QEC_DIAG_PIDS="$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader,nounits)"
        if [[ -z "$QEC_DIAG_PIDS" ]]; then break; fi
        printf '%s waiting_for_gpu=%s\n' "$(date -u '+%FT%TZ')" "$CUDA_VISIBLE_DEVICES"
        sleep 15
    done
    python -u diagnose.py --group "$QEC_DIAG_GROUP" --output "$QEC_DIAG_OUTPUT/$QEC_DIAG_GROUP" \
        2>&1 | tee "$QEC_DIAG_OUTPUT/$QEC_DIAG_GROUP.log"
done
