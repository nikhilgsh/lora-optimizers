#!/bin/bash
# alloc WORKER: ckpt_signal.py on all 28 sides of layers 5 and 11, polon_seed1 steps 2000/4500/7000/8500, one GPU.
# SPLIT: see ckpt_signal.py
set -eo pipefail
cd /mnt/home/nghosh/lora
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ffcv-pl
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache
D=results/ckpt_signal
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader > $D/node_gpu.txt
timeout 10000 python -u $D/ckpt_signal.py $D/ckpt_signal.json --layers 5,11 > $D/ckpt_signal.log 2>&1
grep -c CKPT_SIGNAL_OK $D/ckpt_signal.log
