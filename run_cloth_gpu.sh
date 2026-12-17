#!/usr/bin/env bash
cd /home/stu2026/stu2400011325/rom_kinematics_final
source ./env_gpu.sh
until grep -q "ALL DONE" runs/gpu_all.log 2>/dev/null; do sleep 60; done
echo "=== cloth $(date +%H:%M:%S) ==="
$ROMKIN_PYTHON scripts/sweep.py --space cloth --gpus 1,2,3,4,5 --runs-dir runs
echo "=== CLOTH DONE $(date +%H:%M:%S) ==="
