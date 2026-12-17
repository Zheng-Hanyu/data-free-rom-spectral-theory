#!/usr/bin/env bash
cd "$(dirname "$0")"
source ./env_gpu.sh
for space in rank_d lambda sigma; do
  echo "=== $space $(date +%H:%M:%S) ==="
  $ROMKIN_PYTHON scripts/sweep.py --space $space --gpus 1,2,3,4,5 --runs-dir runs
done
echo "=== collapse $(date +%H:%M:%S) ==="
$ROMKIN_PYTHON scripts/sweep.py --jobs-file runs/jobs_collapse.json --gpus 1,2,3,4,5 --runs-dir runs
for space in length capacity; do
  echo "=== $space $(date +%H:%M:%S) ==="
  $ROMKIN_PYTHON scripts/sweep.py --space $space --gpus 1,2,3,4,5 --runs-dir runs
done
echo "=== ALL DONE $(date +%H:%M:%S) ==="
