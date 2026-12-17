#!/usr/bin/env bash
cd /home/stu2026/stu2400011325/rom_kinematics_final
source ./env_gpu.sh
until grep -q "FIX EVAL DONE" runs/gpu_fixeval.log 2>/dev/null; do sleep 120; done
echo "=== lambda(d) control $(date +%H:%M:%S) ==="
$ROMKIN_PYTHON scripts/sweep.py --jobs-file runs/jobs_lamdnorm.json --gpus 1,2,3,4,5 --runs-dir runs
echo "=== LAMD DONE $(date +%H:%M:%S) ==="
$ROMKIN_PYTHON scripts/eval_all.py --runs runs --pattern "jobs_lamdnorm/*/model.npz" \
  --gpus 1,2,3,4,5 --n-ref 16 --n-steps 40 --n-modes 8 --maxiter 120
echo "=== LAMD EVAL DONE $(date +%H:%M:%S) ==="
