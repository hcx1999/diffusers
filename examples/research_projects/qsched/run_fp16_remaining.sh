#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
baseline="${1:?Usage: bash run_fp16_remaining.sh BASELINE METHODS_OUT TEST_OUT}"
methods="${2:?Missing methods output}"
test_out="${3:?Missing test output}"
source ../quant_error_compensation/env.sh
run_status() {
    python -c 'import json, sys; print(json.load(open(sys.argv[1]))["status"])' "$1/metadata.json"
}
while [[ "$(run_status "$baseline")" == running ]]; do
    sleep 15
done
if [[ "$(run_status "$baseline")" != complete || ! -s "$baseline/validation/summary.csv" ]]; then
    printf 'FP16 baseline did not complete at %s\n' "$baseline" >&2
    exit 1
fi
export QSCHED_FP16_GPU
QSCHED_FP16_GPU="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["gpu_uuid"])' "$baseline/metadata.json")"
python fp16_audit.py "$baseline" validation
bash run_fp16.sh "$methods" --stage methods --previous "$baseline"
python fp16_audit.py "$methods" methods
bash run_fp16.sh "$test_out" --stage test --previous "$methods"
python fp16_audit.py "$test_out" test
