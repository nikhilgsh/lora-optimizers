#!/bin/bash
# alloc WORKER: atten.py (attenuation baseline + eigenvalue inflation) on 28 sides of layers 5 and 11, polon_seed1 s4500.
# SPLIT: see atten.py
set -eo pipefail
cd /mnt/home/nghosh/lora
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ffcv-pl
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache
D=results/ckpt_signal
timeout 5400 python -u $D/atten.py $D/atten.json --layers 5,11 --n 48 > $D/atten.log 2>&1
grep -c ATTEN_OK $D/atten.log
