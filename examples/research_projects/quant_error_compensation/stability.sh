#!/usr/bin/env bash
set -euo pipefail
QEC_STABILITY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$QEC_STABILITY_DIR/env.sh"
cd "$QEC_STABILITY_DIR"
QEC_STABILITY_OUTPUT="${1:?Usage: bash stability.sh NEW_output_directory}"
mkdir -p "$(dirname -- "$QEC_STABILITY_OUTPUT")"
mkdir "$QEC_STABILITY_OUTPUT"
for QEC_STABILITY_ROUND in 1 2 3; do
    QEC_STABILITY_ATTEMPT=1
    while true; do
        while [[ -n "$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; do
            printf '%s round=%s waiting_for_gpu=%s\n' "$(date -u '+%FT%TZ')" "$QEC_STABILITY_ROUND" "$CUDA_VISIBLE_DEVICES"
            sleep 15
        done
        QEC_STABILITY_NAME="round${QEC_STABILITY_ROUND}_attempt${QEC_STABILITY_ATTEMPT}"
        printf 'running %s\n' "$QEC_STABILITY_NAME" > "$QEC_STABILITY_OUTPUT/status.txt"
        if python -u stability.py --round "$QEC_STABILITY_ROUND" --output "$QEC_STABILITY_OUTPUT/$QEC_STABILITY_NAME" 2>&1 | tee "$QEC_STABILITY_OUTPUT/$QEC_STABILITY_NAME.log"; then
            break
        else
            QEC_STABILITY_STATUS=$?
            if [[ "$QEC_STABILITY_STATUS" != 75 ]]; then
                printf 'failed %s exit=%s\n' "$QEC_STABILITY_NAME" "$QEC_STABILITY_STATUS" > "$QEC_STABILITY_OUTPUT/status.txt"
                exit "$QEC_STABILITY_STATUS"
            fi
            QEC_STABILITY_ATTEMPT=$((QEC_STABILITY_ATTEMPT+1))
        fi
    done
done
printf 'complete\n' > "$QEC_STABILITY_OUTPUT/status.txt"
