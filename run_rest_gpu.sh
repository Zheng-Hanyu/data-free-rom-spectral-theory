#!/usr/bin/env bash
cd /home/stu2026/stu2400011325/rom_kinematics_final
source ./env_gpu.sh
until grep -q "E9 DONE" runs/gpu_e9.log 2>/dev/null; do sleep 60; done
echo "=== cloth $(date +%H:%M:%S) ==="
$ROMKIN_PYTHON scripts/sweep.py --space cloth --gpus 1,2,3,4,5 --runs-dir runs
echo "=== CLOTH DONE $(date +%H:%M:%S) ==="
echo "=== eval $(date +%H:%M:%S) ==="
for space in rank_d lambda sigma jobs_collapse length capacity jobs_e9 cloth; do
  echo "--- $space ---"
  $ROMKIN_PYTHON scripts/eval_all.py --runs runs --pattern "$space/*/model.npz" \
    --gpus 1,2,3,4,5 --n-ref 16 --n-steps 40 --n-modes 8 --maxiter 120
done
echo "=== ALL EVAL DONE $(date +%H:%M:%S) ==="
