#!/usr/bin/env bash
# Activates the GPU environment: JAX 0.10.2 plus the CUDA libraries already present on this
# machine (torch's bundled CUDA 12.4 stack under /opt/miniconda/envs/pubpy), with the
# CuDNN 9.29 wheel that matches what jaxlib was compiled against taking precedence.
ROMKIN_HOME="${ROMKIN_HOME:-/tmp/romkin}"
NV="${ROMKIN_NV:-/opt/miniconda/envs/pubpy/lib/python3.13/site-packages/nvidia}"
CUDNN="$ROMKIN_HOME/env_local/lib/python3.11/site-packages/nvidia/cudnn/lib"
export LD_LIBRARY_PATH="${CUDNN}:$(ls -d $NV/*/lib 2>/dev/null | tr '\n' ':')${LD_LIBRARY_PATH:-}"
export ROMKIN_PYTHON="$ROMKIN_HOME/env_local/bin/python"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
