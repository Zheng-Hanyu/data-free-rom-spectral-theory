#!/usr/bin/env bash
cd /home/stu2026/stu2400011325/rom_kinematics_final
source ./env_gpu.sh
until grep -q "LAMD EVAL DONE" runs/gpu_lamdnorm.log 2>/dev/null; do sleep 120; done
echo "=== C sensitivity $(date +%H:%M:%S) ==="
$ROMKIN_PYTHON scripts/sweep.py --jobs-file runs/jobs_Csens.json --gpus 1,2,3,4,5 --runs-dir runs
echo "=== CSENS DONE $(date +%H:%M:%S) ==="
for m in runs/jobs_Csens/*/model.npz; do
  d=$(dirname "$m")
  $ROMKIN_PYTHON scripts/check_bistable_branches.py --models "$d" --out "$d/branches.json" 2>&1 | tail -2
done
$ROMKIN_PYTHON scripts/eval_all.py --runs runs --pattern "jobs_Csens/*/model.npz" \
  --gpus 1,2,3,4,5 --n-ref 16 --n-steps 40 --n-modes 8 --maxiter 120
echo "=== CSENS EVAL DONE $(date +%H:%M:%S) ==="
