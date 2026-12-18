#!/usr/bin/env bash
set -euo pipefail
QEC_SETUP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
QEC_SETUP_REPO="$(git -C "$QEC_SETUP_DIR" rev-parse --show-toplevel)"
QEC_SETUP_VENV="$(dirname -- "$QEC_SETUP_REPO")/.venv"
python3.11 -m venv "$QEC_SETUP_VENV"
"$QEC_SETUP_VENV/bin/python" -m pip install uv
"$QEC_SETUP_VENV/bin/uv" pip install --python "$QEC_SETUP_VENV/bin/python" \
    torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
if [[ -f "$QEC_SETUP_DIR/environment.lock.txt" ]]; then
    "$QEC_SETUP_VENV/bin/uv" pip install --python "$QEC_SETUP_VENV/bin/python" \
        -r "$QEC_SETUP_DIR/environment.lock.txt"
    "$QEC_SETUP_VENV/bin/uv" pip install --python "$QEC_SETUP_VENV/bin/python" --no-deps -e "$QEC_SETUP_REPO"
else
    "$QEC_SETUP_VENV/bin/uv" pip install --python "$QEC_SETUP_VENV/bin/python" \
        -r "$QEC_SETUP_DIR/requirements.txt" -e "$QEC_SETUP_REPO"
    "$QEC_SETUP_VENV/bin/uv" pip freeze --exclude-editable --python "$QEC_SETUP_VENV/bin/python" \
        > "$QEC_SETUP_DIR/environment.lock.txt"
fi
"$QEC_SETUP_VENV/bin/uv" pip check --python "$QEC_SETUP_VENV/bin/python"
