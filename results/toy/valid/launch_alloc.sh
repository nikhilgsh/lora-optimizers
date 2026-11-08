#!/bin/bash
# usage: launch_alloc.sh <gpu> <name> <outdir> <args...>  -> one srun step on job 7427408, pinned to GPU <gpu>, 8 CPUs.
# --overlap steps all see CUDA_VISIBLE_DEVICES=0 regardless of --gres, so the GPU is pinned explicitly.
# timing basis: T=2000, 22 rates, one rank ~2 min on an A6000 (meanflow r16 measured 1m56s); cap 40 min per step
g=$1; n=$2; o=$3; shift 3
timeout 2400 srun --jobid=7427408 --overlap --exact -n 1 -c 8 bash -lc "export CUDA_VISIBLE_DEVICES=$g && source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl && OMP_NUM_THREADS=8 python /mnt/home/nghosh/lora/scripts/toy/mse_lora_toy.py $* --out $o/$n.json" > $o/$n.log 2>&1
