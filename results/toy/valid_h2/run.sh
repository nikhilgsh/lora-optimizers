#!/bin/bash
# usage: run.sh <gpu_index> <tag> <args...>  -- runs h2_nonlinear_toy.py on one GPU of the shared allocation, log+json under valid_h2/
gpu=$1; tag=$2; shift 2
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
D=/mnt/home/nghosh/lora/results/toy/valid_h2
CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=8 timeout 3000 python /mnt/home/nghosh/lora/scripts/toy/h2_nonlinear_toy.py "$@" --out $D/$tag.json > $D/$tag.log 2>&1
