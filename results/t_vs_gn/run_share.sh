#!/bin/bash
# run_share.sh <share index 1..4> : 50 B16 batches of T_emp / T_fish at the step-400 checkpoint, data seed = share index
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
cd /mnt/home/nghosh/lora
CK=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn
timeout 1500 python -u results/t_vs_gn/t_vs_gn.py --ckpt $CK --tdir $CK/T_share$1 --n_batches 50 --seed $1
