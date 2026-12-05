#!/bin/bash
# jfun_share.sh <seed 1..4>: 50 B16 batches, true targets, at the step-400 checkpoint (same seeds / batches as T_share<seed>)
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
cd /mnt/home/nghosh/lora
C=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn
timeout 900 python -u results/t_vs_gn/jfun_accum.py --ckpt $C/ckpt_step400 --tdir $C/J_bar_share$1 --n_batches 50 --seed $1 --iter_dir $C/iterates
