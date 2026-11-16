#!/bin/bash
# kron_mu_momentum --rside --rside_only: r-side momentum energies vs K-FAC r-side factors, one model load per ckpt.
# A 1-module 8-sample smoke runs first in the same allocation; production runs only if it passes.
# Usage: kron_mu_rside.sh <tag> <ckpt_dir>
set -eo pipefail
TAG=$1; CKPT=$2
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
O=results/momentum_energy
python -u scripts/diag/kron_mu_momentum.py --ckpt "$CKPT" --tag "smoke_$TAG" --layers 7 --modules k_proj,down_proj --n_fit 4 --n_eval 4 \
  --no-part1 --rside --rside_only --out_part2 .tmp_launch/smoke_out/rside_smoke_$TAG.json > .tmp_launch/smoke_out/rside_smoke_$TAG.log 2>&1
grep -q KRON_MU_MOMENTUM_OK .tmp_launch/smoke_out/rside_smoke_$TAG.log || { echo "smoke failed"; exit 3; }
python -u scripts/diag/kron_mu_momentum.py --ckpt "$CKPT" --tag "$TAG" --no-part1 --rside --rside_only \
  --out_part2 $O/rside_$TAG.json > $O/rside_$TAG.log 2> $O/rside_$TAG.err
echo "kron_mu_rside $TAG exit $?"
