#!/bin/bash
# fut_accum.sh <ckpt dir> <out tag>: 2 shares x 50 B16 batches, true targets, 10 sides + every layer's q_proj A/B
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TGN_ALL_Q=1
cd /mnt/home/nghosh/lora
O=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/fut
for s in 1 2; do
  timeout 900 python -u results/t_vs_gn/jfun_accum.py --ckpt "$1" --tdir $O/$2_s$s --n_batches 50 --seed $s
done
echo FUT_ACCUM_DONE $2
