#!/usr/bin/env bash
# Recreate the Python environment for this project.
#
# The environment lives outside the home directory because the home quota is 10 GB and the
# CUDA wheels alone need about 3 GB. Override the location with ROMKIN_HOME.
#
# The venv is called `env_local` (not `env`) because the first attempt at `env` died halfway
# through the CUDA stack; `./env` is a symlink to it so the documented `PY=./env/bin/python`
# keeps working.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
ROMKIN_HOME="${ROMKIN_HOME:-/tmp/romkin_2400011325}"
VENV="$ROMKIN_HOME/env_local"
mkdir -p "$ROMKIN_HOME"

if [ ! -x "$ROMKIN_HOME/_bootstrap/site/bin/uv" ]; then
    echo "== bootstrapping uv =="
    mkdir -p "$ROMKIN_HOME/_bootstrap/dl"
    python3 -m pip download uv --no-deps -d "$ROMKIN_HOME/_bootstrap/dl"
    python3 -m pip install --no-deps --target="$ROMKIN_HOME/_bootstrap/site" \
        "$ROMKIN_HOME"/_bootstrap/dl/uv-*.whl
fi

export PATH="$ROMKIN_HOME/_bootstrap/site/bin:$PATH"
export UV_PYTHON_INSTALL_DIR="$ROMKIN_HOME/_bootstrap/pythons"
export UV_CACHE_DIR="$ROMKIN_HOME/_bootstrap/cache"

echo "== creating venv $VENV =="
uv venv "$VENV" --python 3.11

echo "== installing dependencies =="
# jaxlib 0.10.2 is compiled against CuDNN 9.8+, but the CUDA stack already on this machine
# ships 9.1, so the matching CuDNN wheel is installed explicitly and prepended to
# LD_LIBRARY_PATH by env_gpu.sh.
uv pip install --python "$VENV/bin/python" \
    "jax[cuda12]==0.10.2" "nvidia-cudnn-cu12==9.29.0.40" \
    numpy scipy matplotlib pyyaml pandas optax pytest polyscope

ln -sfn "$VENV" "$ROOT/env"
echo "== done: $ROOT/env -> $VENV =="
echo "== source ./env_gpu.sh before running anything on the GPU =="
