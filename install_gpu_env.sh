#!/usr/bin/env bash
# Install the CUDA stack one package at a time so that every finished download stays in the
# uv cache; a killed run then resumes instead of restarting from scratch.
set -u
ROMKIN_HOME="${ROMKIN_HOME:-/tmp/romkin}"
# 注意：本脚本已被 setup_env.sh 取代（它当年在 nvidia-cublas-cu12 处中断，
# 建出的 env 里没有 jax）。保留只为记录当时的安装过程。
export PATH="$ROMKIN_HOME/_bootstrap/site/bin:$PATH"
export UV_PYTHON_INSTALL_DIR="$ROMKIN_HOME/_bootstrap/pythons"
export UV_CACHE_DIR="$ROMKIN_HOME/_bootstrap/cache"
PY="$ROMKIN_HOME/env/bin/python"
LOG="$ROMKIN_HOME/install.log"

PKGS=(
  nvidia-nvjitlink-cu12==12.9.86
  nvidia-cuda-runtime-cu12==12.9.79
  nvidia-cuda-nvrtc-cu12==12.9.86
  nvidia-cuda-nvcc-cu12==12.9.86
  nvidia-cuda-cccl-cu12==12.9.27
  nvidia-cuda-cupti-cu12==12.9.79
  nvidia-cublas-cu12==12.9.3.13
  nvidia-cudnn-cu12==9.29.0.40
  nvidia-cufft-cu12==11.4.1.4
  nvidia-cusolver-cu12==11.7.5.82
  nvidia-cusparse-cu12==12.5.10.65
  nvidia-nccl-cu12==2.32.7
  nvidia-nvshmem-cu12==3.9.1
  ml-dtypes==0.7.0
  opt-einsum==3.4.0
  numpy==2.4.6
  scipy==1.17.1
  jaxlib==0.10.2
  jax-cuda12-pjrt==0.10.2
  jax-cuda12-plugin==0.10.2
  jax==0.10.2
)

echo "=== start $(date +%H:%M:%S) ===" >> "$LOG"
for pkg in "${PKGS[@]}"; do
    if uv pip install --python "$PY" --no-deps "$pkg" >> "$LOG" 2>&1; then
        echo "OK   $pkg $(date +%H:%M:%S)" >> "$LOG"
    else
        echo "FAIL $pkg $(date +%H:%M:%S)" >> "$LOG"
    fi
done

echo "=== extras $(date +%H:%M:%S) ===" >> "$LOG"
uv pip install --python "$PY" matplotlib pyyaml pandas optax pytest polyscope >> "$LOG" 2>&1
echo "=== done $(date +%H:%M:%S) ===" >> "$LOG"
"$PY" -c "import jax; print('jax', jax.__version__, jax.devices())" >> "$LOG" 2>&1
