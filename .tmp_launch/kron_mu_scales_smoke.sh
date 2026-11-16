#!/bin/bash
# Smoke for kron_mu_momentum --scales: 1 layer, 2 modules, 12 samples, PoLoRA r256 ckpt (runs on an allocation).
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p .tmp_launch/smoke_out
timeout 900 python -u scripts/diag/kron_mu_momentum.py --ckpt /mnt/ceph/users/nghosh/lora_ckpt/e17_long/r256_S0.036/milestones/ckpt_step9000 --tag smoke --layers 7 --modules q_proj,down_proj --n_fit 8 --n_eval 4 --no-part1 --scales --out_part2 .tmp_launch/smoke_out/scales_smoke.json > .tmp_launch/smoke_out/scales_smoke.log 2>&1
echo "scales smoke exit $?"
