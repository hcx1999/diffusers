#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
baseline="${1:?Provide new baseline, methods and test directories}"
methods="${2:?Missing methods output}"
test_out="${3:?Missing test output}"
shift 3
bash run_fp16.sh "$baseline" "$@"
bash run_fp16_remaining.sh "$baseline" "$methods" "$test_out"
