#!/usr/bin/env bash
set -euo pipefail
QEC_SUITE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$QEC_SUITE_DIR/env.sh"
cd "$QEC_SUITE_DIR"
QEC_SUITE_CONFIG="${1:?Usage: bash run_suite.sh resolved_config unique_tag}"
QEC_SUITE_TAG="${2:?Specify a unique tag using letters, digits, and underscores}"
[[ "$QEC_SUITE_TAG" =~ ^[a-zA-Z0-9_]+$ ]]
mkdir -p outputs
QEC_SUITE_STATUS="outputs/suite_${QEC_SUITE_TAG}.status"
[[ ! -e "$QEC_SUITE_STATUS" ]]
QEC_SUITE_STAGE=starting
QEC_SUITE_OUTPUT=none
qec_suite_status() {
    printf 'stage=%s\nstatus=%s\nconfig=%s\noutput=%s\ngpu_policy=wait_for_idle_and_guard_samples\nupdated_utc=%s\npid=%s\n' \
        "$QEC_SUITE_STAGE" "$1" "$QEC_SUITE_CONFIG" "$QEC_SUITE_OUTPUT" "$(date -u '+%FT%TZ')" "$$" > "$QEC_SUITE_STATUS"
}
trap 'QEC_SUITE_RC=$?; qec_suite_status failed; exit "$QEC_SUITE_RC"' ERR
for QEC_SUITE_STAGE in debug initial formal; do
    QEC_SUITE_ATTEMPT=1
    while true; do
        QEC_SUITE_OUTPUT="outputs/sd3_${QEC_SUITE_STAGE}_${QEC_SUITE_TAG}_attempt${QEC_SUITE_ATTEMPT}"
        qec_suite_status running
        if QEC_REQUIRE_IDLE_GPU=1 bash benchmark.sh "$QEC_SUITE_CONFIG" "$QEC_SUITE_STAGE" "$QEC_SUITE_OUTPUT"; then
            break
        else
            QEC_SUITE_RC=$?
            if [[ "$QEC_SUITE_RC" != 75 ]]; then qec_suite_status failed; exit "$QEC_SUITE_RC"; fi
            qec_suite_status retrying_after_contention
            QEC_SUITE_ATTEMPT=$((QEC_SUITE_ATTEMPT + 1))
        fi
    done
    qec_suite_status complete
done
QEC_SUITE_STAGE=all
qec_suite_status complete
