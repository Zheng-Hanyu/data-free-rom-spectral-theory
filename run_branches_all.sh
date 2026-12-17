#!/usr/bin/env bash
cd /home/stu2026/stu2400011325/rom_kinematics_final
source ./env_gpu.sh
until grep -q "CSENS EVAL DONE" runs/gpu_csens.log 2>/dev/null; do sleep 180; done
echo "=== 屈曲支投影（全部 bistable 模型）$(date +%H:%M:%S) ==="
MODELS=$(ls -d runs/rank_d/bistable_* runs/jobs_e9/bistable_* runs/jobs_alpha/bistable_* \
            runs/jobs_lamdnorm/bistable_* runs/jobs_Csens/bistable_* 2>/dev/null)
$ROMKIN_PYTHON scripts/check_bistable_branches.py --models $MODELS \
  --out runs/bistable_branches_all.json
echo "=== BRANCHES DONE $(date +%H:%M:%S) ==="
