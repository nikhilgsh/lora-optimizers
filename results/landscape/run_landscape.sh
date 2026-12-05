#!/bin/bash
# Render the landscape figures off the workstation (CPU only, no model loads).
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NT=4 CUDA_VISIBLE_DEVICES= timeout 1800 \
  python results/landscape/plot_landscape.py "$@" > results/landscape/run.log 2>&1
echo LANDSCAPE_DONE >> results/landscape/run.log
