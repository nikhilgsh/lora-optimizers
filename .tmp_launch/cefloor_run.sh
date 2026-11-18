#!/bin/bash
# population-objective floor runs for the CE LoRA toy (cal_a1 problem: base_scale 1, delta_scale 0.3); stream arg = lora|full
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora
export PYTHONPATH=/mnt/home/nghosh/lora OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
st=$1; shift
for s in "$@"; do
  python scripts/toy/lora_teacher_ce_floor.py --out results/lora_teacher_ce/floor_runs.jsonl --student $st --init_seed $s \
    --base_scale 1 --delta_scale 0.3 --lrs 1e-2,3e-3,1e-3,3e-4,1e-4,3e-5,1e-5 --phase_steps 8000 --eval_every 500
done
echo FLOORDONE_$st
