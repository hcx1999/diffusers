QEC_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
QEC_REPO_DIR="$(git -C "$QEC_PROJECT_DIR" rev-parse --show-toplevel)"
QEC_WORKSPACE_DIR="$(dirname -- "$QEC_REPO_DIR")"
source "$QEC_WORKSPACE_DIR/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES="${QEC_GPU_UUID:-GPU-6b32b796-3c62-dd71-54e1-6c9241567535}"
export HF_HOME="$QEC_WORKSPACE_DIR/cache/huggingface"
export TORCH_HOME="$QEC_WORKSPACE_DIR/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$QEC_WORKSPACE_DIR/cache/inductor"
export TRITON_CACHE_DIR="$QEC_WORKSPACE_DIR/cache/triton"
export TORCH_EXTENSIONS_DIR="$QEC_WORKSPACE_DIR/cache/torch_extensions"
if [[ -x "$QEC_WORKSPACE_DIR/toolchain/bin/x86_64-conda-linux-gnu-gcc" ]]; then
    export CC="$QEC_WORKSPACE_DIR/toolchain/bin/x86_64-conda-linux-gnu-gcc"
    export CXX="$QEC_WORKSPACE_DIR/toolchain/bin/x86_64-conda-linux-gnu-g++"
fi
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8
