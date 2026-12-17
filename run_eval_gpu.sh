#!/usr/bin/env bash
cd /home/stu2026/stu2400011325/rom_kinematics_final
source ./env_gpu.sh
until grep -q "ALL DONE" runs/gpu_all.log 2>/dev/null && grep -q "CLOTH DONE" runs/gpu_cloth.log 2>/dev/null; do sleep 90; done
echo "=== eval $(date +%H:%M:%S) ==="
for space in rank_d lambda sigma collapse length capacity; do
  echo "--- $space ---"
  $ROMKIN_PYTHON scripts/eval_all.py --runs runs --pattern "$space/*/model.npz" \
    --gpus 1,2,3,4,5 --n-ref 24 --n-steps 60 --n-modes 8 --maxiter 150
done
echo "=== EVAL DONE $(date +%H:%M:%S) ==="
