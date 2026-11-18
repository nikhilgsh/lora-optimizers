#!/bin/bash
# centering-mechanism hybrid rows (C⁻¹/diagonal swap), CE LoRA toy, nys B128 lr1 steps 150, 300
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
L=results/lora_teacher_ce/centermech_hybrid_logs; mkdir -p $L
nvidia-smi --query-gpu=name --format=csv,noheader > $L/gpu.txt
git rev-parse HEAD > $L/commit.txt
python scripts/toy/lora_teacher_ce_centermech.py --out results/lora_teacher_ce/centermech_hybrid_b128.json --parts b128 \
  --b128_states 150,300 --hybrid --base_scale 1 --delta_scale 0.3 > $L/b128.log 2>&1
echo ALLDONE
