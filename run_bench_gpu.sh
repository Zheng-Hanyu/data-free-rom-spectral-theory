#!/usr/bin/env bash
cd /home/stu2026/stu2400011325/rom_kinematics_final
source ./env_gpu.sh
until grep -q "REEVAL DONE" runs/gpu_reeval.log 2>/dev/null; do sleep 180; done
echo "=== 性能基准 $(date +%H:%M:%S) ==="
$ROMKIN_PYTHON scripts/benchmark.py --n-steps 60 --settle 40 --maxiter 150 \
  --models runs/rank_d/bistable_fixed_d4_s11_iters1000000 \
           runs/rank_d/bistable_fixed_d32_s11_iters1000000 \
           runs/jobs_e9/bistable_fixed_d32_s11_iters1000000_sigma_dnorm4.0 \
           runs/rank_d/cantilever_fixed_d32_s11_iters1000000 \
           runs/jobs_e9/cantilever_fixed_d32_s11_iters1000000_sigma_dnorm4.0 \
           runs/modal/bistable_modal_d32 runs/modal/cantilever_modal_d32 \
  --out runs/benchmark.json
echo "=== BENCH DONE $(date +%H:%M:%S) ==="
