#!/bin/bash
cd /home/stu2026/stu2400011325/rom_kinematics_final
export ROMKIN_PYTHON=/tmp/romkin_2400011325/env_cpu/bin/python
export OMP_NUM_THREADS=8
PY=/tmp/romkin_2400011325/env_cpu/bin/python
while pgrep -f "cpu_queue.sh" > /dev/null; do sleep 30; done
echo "=== method comparison 200k $(date +%H:%M:%S) ==="
$PY scripts/sweep.py --space method200k --gpus 1,2,3,4,5,6 --runs-dir runs --max-parallel 6 \
  --override '{"system":["bistable"],"method":["fixed","fae","paas","paas_shuffle","combined"],"latent_dim":[8],"seed":[0,1],"iters":[200000]}'
echo "=== queue2 done $(date +%H:%M:%S) ==="
