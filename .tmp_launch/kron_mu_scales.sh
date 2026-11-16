#!/bin/bash
# kron_mu_momentum --scales (part 2 + per-coordinate scales, no part 1), one model load per checkpoint.
# Usage: kron_mu_scales.sh <tag> <ckpt_dir>
set -eo pipefail
TAG=$1; CKPT=$2
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p results/momentum_energy
python -u scripts/diag/kron_mu_momentum.py --ckpt "$CKPT" --tag "$TAG" --no-part1 --scales \
  --out_part2 results/momentum_energy/scales_$TAG.json \
  > results/momentum_energy/scales_$TAG.log 2> results/momentum_energy/scales_$TAG.err
echo "kron_mu_scales $TAG exit $?"
