#!/bin/bash
cd /home/stu2026/stu2400011325/rom_kinematics_final
export ROMKIN_PYTHON=/tmp/romkin_2400011325/env_cpu/bin/python
export OMP_NUM_THREADS=8
PY=/tmp/romkin_2400011325/env_cpu/bin/python
while pgrep -f "sweep.py --space probe" > /dev/null; do sleep 30; done
echo "=== sigma sweep $(date +%H:%M:%S) ==="
$PY scripts/sweep.py --space probe --gpus 1,2,3,4 --runs-dir runs --max-parallel 4 \
  --override '{"system":["bistable"],"method":["fixed"],"latent_dim":[8],"seed":[0],"iters":[200000],"sigma":[0.0001,0.001,0.01,0.1]}'
echo "=== sigma~1/d sweep $(date +%H:%M:%S) ==="
$PY scripts/sweep.py --jobs-file runs/probe_jobs_sigma_d.json --gpus 1,2,3,4 --runs-dir runs --max-parallel 4
echo "=== queue done $(date +%H:%M:%S) ==="
