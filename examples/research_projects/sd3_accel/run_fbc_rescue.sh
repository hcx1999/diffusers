#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root="${1:?Provide a new FBC rescue directory}"
mkdir -- "$root"
export SD3_ACCEL_ANY_GPU=1 SD3_ACCEL_WAIT=1 SD3_ACCEL_POLL_SECONDS=5
requested_gpu="${SD3_ACCEL_GPU:-}"
end=$((SECONDS + 1800))
selected=""
for backend in static_fbc eager_fbc; do
    remaining=$((end - SECONDS))
    if ((remaining < 20)); then break; fi
    if [[ "$backend" == static_fbc ]]; then
        phase_end=$((SECONDS + 1170))
        compile_budget=960
    else
        phase_end=$end
        compile_budget=330
    fi
    attempt=0
    while ((SECONDS < phase_end)); do
        attempt=$((attempt+1))
        target="$root/${backend}_probe${attempt}"
        left=$((phase_end - SECONDS))
        budget=$((left < compile_budget ? left : compile_budget))
        if timeout --kill-after=12 "${left}s" bash run.sh fbc --phase probe --backend "$backend" \
                --output "$target" --budget "$budget"; then
            if [[ -z "$selected" ]] && python3 -c 'import json,sys; raise SystemExit(not json.load(open(sys.argv[1]))["useful"])' "$target/decision.json"; then
                selected="$backend"
            fi
            break
        else
            status=$?
        fi
        printf '%s %s probe exit %s\n' "$(date -u +%FT%TZ)" "$backend" "$status"
        if [[ "$status" != 75 ]]; then break; fi
    done
done
if [[ -z "$selected" ]]; then
    printf 'completed_probe_window_no_eligible_backend\n' > "$root/rescue_status.txt"
    exit 0
fi
printf '%s\n' "$selected" > "$root/selected_backend.txt"
for phase in smoke validation; do
    out="$root/$phase"
    if [[ -n "$requested_gpu" ]]; then
        export SD3_ACCEL_GPU="$requested_gpu"
    else
        unset SD3_ACCEL_GPU
    fi
    args=()
    if [[ "$phase" == validation ]]; then
        if ! python3 -c 'import json,sys; raise SystemExit(not bool(json.load(open(sys.argv[1]))["methods"]))' "$root/smoke/selection.json"; then
            printf 'completed_smoke_no_eligible_configuration\n' > "$root/rescue_status.txt"
            exit 0
        fi
        args=(--source "$root/smoke")
    fi
    while true; do
        if [[ -s "$out/environment.json" ]]; then
            export SD3_ACCEL_GPU
            SD3_ACCEL_GPU="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["cuda_visible_devices"])' "$out/environment.json")"
        fi
        if bash run.sh fbc --phase "$phase" --backend "$selected" --output "$out" --budget 3600 "${args[@]}"; then
            break
        else
            status=$?
        fi
        if [[ "$status" != 75 ]]; then exit "$status"; fi
        printf '%s %s paused by GPU competition, continuing from saved calls\n' "$(date -u +%FT%TZ)" "$phase"
    done
done
printf 'validation120_complete\n' > "$root/rescue_status.txt"
