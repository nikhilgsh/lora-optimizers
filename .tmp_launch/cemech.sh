#!/bin/bash
# centering-mechanism probe, CE LoRA toy: B128 lr1 and B16 lr0.3 nys/nys_c trajectories + the swap's DiMuon state, in parallel on one GPU
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
L=results/lora_teacher_ce/centermech_logs; mkdir -p $L
nvidia-smi --query-gpu=name --format=csv,noheader > $L/gpu.txt
git rev-parse HEAD > $L/commit.txt
for part in b128 b16 swap; do
  python scripts/toy/lora_teacher_ce_centermech.py --out results/lora_teacher_ce/centermech_$part.json --parts $part \
    --base_scale 1 --delta_scale 0.3 > $L/$part.log 2>&1 &
done
wait
echo ALLDONE
