#!/usr/bin/env bash
set -euo pipefail
QEC_TC_SCRIPT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
QEC_TC_REPO="$(git -C "$QEC_TC_SCRIPT" rev-parse --show-toplevel)"
QEC_TC_ROOT="$(dirname -- "$QEC_TC_REPO")"
export CONDA_PKGS_DIRS="$QEC_TC_ROOT/cache/conda"
if [[ ! -x "$QEC_TC_ROOT/toolchain/bin/x86_64-conda-linux-gnu-gcc" ]]; then
    if [[ -f "$QEC_TC_SCRIPT/toolchain.lock.txt" ]]; then
        conda create --prefix "$QEC_TC_ROOT/toolchain" --file "$QEC_TC_SCRIPT/toolchain.lock.txt" -y
    else
        conda create --prefix "$QEC_TC_ROOT/toolchain" --override-channels -c conda-forge \
            'gcc_linux-64=13' 'gxx_linux-64=13' -y
    fi
fi
if [[ ! -f "$QEC_TC_SCRIPT/toolchain.lock.txt" ]]; then
    conda list --prefix "$QEC_TC_ROOT/toolchain" --explicit > "$QEC_TC_SCRIPT/toolchain.lock.txt"
fi
"$QEC_TC_ROOT/toolchain/bin/x86_64-conda-linux-gnu-gcc" --version
"$QEC_TC_ROOT/toolchain/bin/x86_64-conda-linux-gnu-g++" --version
