#!/usr/bin/env bash
# Install the CUDA stack from wheels that were downloaded on another machine.
#
#   python3 scripts/fetch_wheels.py wheels      # on the fast machine
#   scp -r wheels <server>:$ROMKIN_HOME/wheels
#   bash install_gpu_env_local.sh               # on the server
set -u
ROMKIN_HOME="${ROMKIN_HOME:-/tmp/romkin}"
# 注意：本脚本已被 setup_env.sh 取代（它当年在 nvidia-cublas-cu12 处中断，
# 建出的 env 里没有 jax）。保留只为记录当时的安装过程。
WHEELS="${1:-$ROMKIN_HOME/wheels}"
export PATH="$ROMKIN_HOME/_bootstrap/site/bin:$PATH"
export UV_PYTHON_INSTALL_DIR="$ROMKIN_HOME/_bootstrap/pythons"
export UV_CACHE_DIR="$ROMKIN_HOME/_bootstrap/cache"
PY="$ROMKIN_HOME/env/bin/python"
LOG="$ROMKIN_HOME/install_local.log"

if [ ! -d "$WHEELS" ]; then
    echo "no wheel directory at $WHEELS" >&2
    exit 1
fi

echo "=== start $(date +%H:%M:%S), $(ls "$WHEELS" | wc -l) wheels ===" | tee -a "$LOG"
uv pip install --python "$PY" --no-index --find-links "$WHEELS" \
    "jax[cuda12]" numpy scipy matplotlib pyyaml pandas optax pytest polyscope 2>&1 | tee -a "$LOG"

echo "=== done $(date +%H:%M:%S) ===" | tee -a "$LOG"
"$PY" -c "import jax; print('jax', jax.__version__, jax.devices())" 2>&1 | tee -a "$LOG"
