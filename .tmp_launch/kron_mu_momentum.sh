#!/bin/bash
# kron_mu_momentum: mu/rank-1 Kronecker fits (part 1) and momentum-energy assumptions (part 2), one model load per checkpoint.
# Usage: kron_mu_momentum.sh <tag> <ckpt_dir> [extra args, e.g. --no-part1]
set -eo pipefail
TAG=$1; CKPT=$2; shift 2
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p results/kron_headroom results/momentum_energy
python -u scripts/diag/kron_mu_momentum.py --ckpt "$CKPT" --tag "$TAG" \
  --out_part1 results/kron_headroom/mu_rank1_$TAG.json --out_part2 results/momentum_energy/assumptions_$TAG.json "$@" \
  > results/momentum_energy/$TAG.log 2> results/momentum_energy/$TAG.err
echo "kron_mu_momentum $TAG exit $?"
