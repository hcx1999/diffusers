#!/usr/bin/env bash
set -euo pipefail
QEC_BENCH_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$QEC_BENCH_DIR/env.sh"
cd "$QEC_BENCH_DIR"
QEC_CONFIG="${1:?Usage: bash benchmark.sh resolved_config split output_root [prompt_limit]}"
QEC_SPLIT="${2:?Specify debug, initial, or formal}"
QEC_OUTPUT="${3:?Specify a NEW output directory}"
QEC_EXTRA=()
if [[ -n "${4:-}" ]]; then QEC_EXTRA=(--limit "$4"); fi
QEC_GUARD=()
if [[ "${QEC_REQUIRE_IDLE_GPU:-0}" == 1 ]]; then QEC_GUARD=(--require-idle-gpu); fi
qec_wait_for_gpu() {
    if [[ "${QEC_REQUIRE_IDLE_GPU:-0}" != 1 ]]; then return; fi
    while true; do
        QEC_ACTIVE_PIDS="$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader,nounits)"
        if [[ -z "$QEC_ACTIVE_PIDS" ]]; then return; fi
        printf '%s waiting_for_gpu=%s active_pids=%s\n' "$(date -u '+%FT%TZ')" "$CUDA_VISIBLE_DEVICES" "${QEC_ACTIVE_PIDS//$'\n'/,}"
        sleep 30
    done
}
mkdir -p "$(dirname -- "$QEC_OUTPUT")"
mkdir "$QEC_OUTPUT"
for QEC_GROUP in A B; do
    qec_wait_for_gpu
    python run.py --config "$QEC_CONFIG" --split "$QEC_SPLIT" --group "$QEC_GROUP" \
        --output "$QEC_OUTPUT/$QEC_GROUP" "${QEC_EXTRA[@]}" "${QEC_GUARD[@]}" 2>&1 | tee "$QEC_OUTPUT/$QEC_GROUP.log"
done
qec_wait_for_gpu
python evaluate.py --fp16 "$QEC_OUTPUT/A" --fp8 "$QEC_OUTPUT/B" \
    --output "$QEC_OUTPUT/evaluation" --device cuda 2>&1 | tee "$QEC_OUTPUT/evaluation.log"
