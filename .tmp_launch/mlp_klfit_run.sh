#!/bin/bash
# usage: mlp_klfit_run.sh <gpu> groups <layers> <tag> | <gpu> klfit <layers> <tag> [families] [--iss]
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora
export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1
CK=/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1/ckpt_step1125
L=results/mlp_klfit/logs/$2_$4.log
if [ "$2" = groups ]; then
  timeout 3600 python -u scripts/diag/mlp_klfit.py gather_groups --ckpt $CK --layers $3 \
    --small_out /mnt/ceph/users/nghosh/mlp_wide_structure/groups_tgt_$4_step1125.pt --out results/mlp_klfit/groups_$4.json > $L 2>&1
else
  timeout 5400 python -u scripts/diag/mlp_klfit.py klfit --layers $3 ${5:+--families $5} $6 --out results/mlp_klfit/klfit_$4.json > $L 2>&1
fi
echo EXIT $? >> $L
