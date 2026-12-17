#!/usr/bin/env bash
cd /home/stu2026/stu2400011325/rom_kinematics_final
source ./env_gpu.sh
until grep -q "CLOTH DONE" runs/gpu_cloth.log 2>/dev/null; do sleep 90; done
echo "=== E9 $(date +%H:%M:%S) ==="
$ROMKIN_PYTHON scripts/sweep.py --jobs-file runs/jobs_e9.json --gpus 1,2,3,4,5 --runs-dir runs
echo "=== E9 DONE $(date +%H:%M:%S) ==="
