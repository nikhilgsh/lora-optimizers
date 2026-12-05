#!/bin/bash
# genx worker: per-side theta fit in the coupled model; CPU only, no HF model
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32
python results/fspace/theta_side_fit.py > results/fspace/theta_side_fit.log 2>&1
grep -c THETA_SIDE_DONE results/fspace/theta_side_fit.log
