#!/bin/bash
# genx worker: unrestricted-gain oracle in the own-channel coupled model; CPU only, no HF model
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32
python results/fspace/oracle_own.py 150 > results/fspace/oracle_own.log 2>&1
grep -c ORACLE_OWN_DONE results/fspace/oracle_own.log
