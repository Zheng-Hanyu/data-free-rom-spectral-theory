#!/usr/bin/env bash
cd /home/stu2026/stu2400011325/rom_kinematics_final
source ./env_gpu.sh
until grep -q "BRANCHES DONE" runs/gpu_branches.log 2>/dev/null; do sleep 180; done
echo "=== 重跑关键评测（带中位数）$(date +%H:%M:%S) ==="
for space in rank_d jobs_e9 jobs_alpha jobs_Csens jobs_lamdnorm; do
  echo "--- $space ---"
  $ROMKIN_PYTHON scripts/eval_all.py --runs runs --pattern "$space/*/model.npz" \
    --gpus 1,2,3,4,5 --n-ref 16 --n-steps 40 --n-modes 8 --maxiter 120 --force
done
echo "=== REEVAL DONE $(date +%H:%M:%S) ==="
