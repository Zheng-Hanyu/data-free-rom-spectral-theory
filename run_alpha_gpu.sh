#!/usr/bin/env bash
cd /home/stu2026/stu2400011325/rom_kinematics_final
source ./env_gpu.sh
until grep -q "ALL EVAL DONE" runs/gpu_rest.log 2>/dev/null; do sleep 90; done
echo "=== alpha ablation $(date +%H:%M:%S) ==="
$ROMKIN_PYTHON scripts/sweep.py --jobs-file runs/jobs_alpha.json --gpus 1,2,3,4,5 --runs-dir runs
echo "=== ALPHA DONE $(date +%H:%M:%S) ==="
