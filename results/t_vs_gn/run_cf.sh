#!/bin/bash
# run_cf.sh <share 0..3>: 25 B16 batches of T_raw / T_bar / T_fish(w̄) over the 40 saved iterates
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
cd /mnt/home/nghosh/lora
C=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn
timeout 1500 python -u results/t_vs_gn/cf.py --iter_dir $C/iterates --tdir $C/CF_share$1 --n_batches 25 --share $1
