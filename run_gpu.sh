#!/usr/bin/env bash
# Run any command with the GPU environment active, e.g.  ./run_gpu.sh scripts/train.py --system bistable --out runs/x
set -e
cd "$(dirname "$0")"
source ./env_gpu.sh
exec "$ROMKIN_PYTHON" "$@"
