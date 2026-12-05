#!/bin/bash
# smoke: 2 batches at an existing B16 checkpoint, with the hook-vs-autograd gradient check
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
cd /mnt/home/nghosh/lora
mkdir -p /mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn_smoke
python -u results/t_vs_gn/t_vs_gn.py --ckpt /mnt/ceph/users/nghosh/lora_ckpt/ema_polon_lin0_k256_llama32_openmath_r256_b16/task_2/ckpt_step4000 \
  --tdir /mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn_smoke --n_batches 2 --check "$@"
