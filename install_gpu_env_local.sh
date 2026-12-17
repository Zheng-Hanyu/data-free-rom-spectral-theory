#!/usr/bin/env bash
# Install the CUDA stack from wheels that were downloaded on another machine.
#
#   python3 scripts/fetch_wheels.py wheels      # on the fast machine
#   scp -r wheels <server>:/tmp/romkin_2400011325/wheels
#   bash install_gpu_env_local.sh               # on the server
set -u
WHEELS="${1:-/tmp/romkin_2400011325/wheels}"
export PATH="/tmp/romkin_2400011325/_bootstrap/site/bin:$PATH"
export UV_PYTHON_INSTALL_DIR="/tmp/romkin_2400011325/_bootstrap/pythons"
export UV_CACHE_DIR="/tmp/romkin_2400011325/_bootstrap/cache"
PY=/tmp/romkin_2400011325/env/bin/python
LOG=/tmp/romkin_2400011325/install_local.log

if [ ! -d "$WHEELS" ]; then
    echo "no wheel directory at $WHEELS" >&2
    exit 1
fi

echo "=== start $(date +%H:%M:%S), $(ls "$WHEELS" | wc -l) wheels ===" | tee -a "$LOG"
uv pip install --python "$PY" --no-index --find-links "$WHEELS" \
    "jax[cuda12]" numpy scipy matplotlib pyyaml pandas optax pytest polyscope 2>&1 | tee -a "$LOG"

echo "=== done $(date +%H:%M:%S) ===" | tee -a "$LOG"
"$PY" -c "import jax; print('jax', jax.__version__, jax.devices())" 2>&1 | tee -a "$LOG"
