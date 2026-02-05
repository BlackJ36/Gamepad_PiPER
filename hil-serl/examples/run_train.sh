#!/bin/bash
# HIL-SERL training launcher with NVIDIA library paths for JAX 0.6+
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$SCRIPT_DIR/../../.venv"
NVIDIA_DIR="$VENV_DIR/lib/python3.10/site-packages/nvidia"

export LD_LIBRARY_PATH="$NVIDIA_DIR/cusparse/lib:$NVIDIA_DIR/cublas/lib:$NVIDIA_DIR/cufft/lib:$NVIDIA_DIR/cusolver/lib:$NVIDIA_DIR/cudnn/lib:$NVIDIA_DIR/nccl/lib:$NVIDIA_DIR/nvjitlink/lib:$NVIDIA_DIR/cuda_runtime/lib:$NVIDIA_DIR/cuda_cupti/lib:${LD_LIBRARY_PATH:-}"

exec "$VENV_DIR/bin/python" "$@"
