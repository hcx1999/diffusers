#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
phase0="${1:?provide the phase 0 and 0.5 output directory}"
stock="${2:?provide a new phase 1 output directory}"
worker="${3:?provide the phase 0 launcher PID to monitor}"
source ../quant_error_compensation/env.sh
while kill -0 "$worker" 2>/dev/null && [[ "$(ps -o stat= -p "$worker")" != Z* ]]; do
    sleep 10
done
export SD3_ACCEL_GPU
SD3_ACCEL_GPU="$(python -B - "$phase0" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
status = json.loads((run / "metadata.json").read_text())
if status.get("phase0") != "complete" or status.get("phase0_5") not in ("complete", "timed_out"):
    raise SystemExit("Phase 0 and the probe decision are required")
print(status["gpu_uuid"])
PY
)"
export SD3_ACCEL_WAIT=1
exec bash run.sh stock --phase0 "$phase0" --phase0-5 "$phase0" --output "$stock" --budget-seconds 3600
