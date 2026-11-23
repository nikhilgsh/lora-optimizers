#!/bin/bash
# usage: mlp_dweight_run.sh <k in 0..3>: gather rows 320000+768k (6 draws), wait for all 4 parts, score layers k,k+4,k+8,k+12
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1
CK=/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1/ckpt_step1125
D=/mnt/ceph/users/nghosh/mlp_dweight; mkdir -p $D results/mlp_dweight/logs
k=$1; L=results/mlp_dweight/logs
nvidia-smi --query-gpu=name,memory.total --format=csv > $L/gpu_$k.txt
timeout 1500 python -u scripts/diag/mlp_dweight.py gather --ckpt $CK --n_draws 6 --data_offset $((320000 + 768 * k)) \
  --out $D/dw_p${k}_step1125.pt > $L/gather_$k.log 2>&1
echo EXIT $? >> $L/gather_$k.log
for i in $(seq 1 120); do
  [ -f $D/dw_p0_step1125.pt ] && [ -f $D/dw_p1_step1125.pt ] && [ -f $D/dw_p2_step1125.pt ] && [ -f $D/dw_p3_step1125.pt ] && break
  sleep 15
done
P=$D/dw_p0_step1125.pt,$D/dw_p1_step1125.pt,$D/dw_p2_step1125.pt,$D/dw_p3_step1125.pt
timeout 2400 python -u scripts/diag/mlp_dweight.py score --parts $P --layers $((15-k)),$((11-k)),$((7-k)),$((3-k)) \
  --out results/mlp_dweight/score_$k.json > $L/score_$k.log 2>&1
echo EXIT $? >> $L/score_$k.log
