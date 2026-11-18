#!/bin/bash
# usage: scorecard_llm.sh <tag> <ckpt|base> [extra args]   (runs inside the scorecard allocation)
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache OMP_NUM_THREADS=8
tag=$1; ck=$2; shift 2
python scripts/diag/bnoise_llm.py --ckpt "$ck" --tag "$tag" --out results/alignment/bnoise_llm.jsonl "$@"
