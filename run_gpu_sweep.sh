#!/usr/bin/env bash
# Run the experiment scheduler with the GPU environment active.
set -e
cd "$(dirname "$0")"
source ./env_gpu.sh
exec "$ROMKIN_PYTHON" scripts/sweep.py "$@"
