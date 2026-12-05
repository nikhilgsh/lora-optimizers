#!/bin/bash
# One `pop_truth_estimators.py gen` pass at a frozen checkpoint (chunk sums of the E0 / E1 / E2 statistics, ~37 GB).
#   usage: pop_truth_estimators_gen.sh <code dir> <ckpt_stepN dir> <out dir> <log>
code=$1; ck=$2; out=$3; log=$4
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONPATH=$code PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
unset LORA_DUMP_STREAM_SIDES LORA_DUMP_STREAM_UNTIL
mkdir -p "$out" "$(dirname "$log")"
rc=0
(cd "$code" && timeout 3000 python -u scripts/diag/pop_truth_estimators.py gen --ckpt "$ck" --out_dir "$out" \
    --n_draws 128 --data_offset 320000 > "$log" 2>&1) || rc=$?
echo "EST_EXIT $rc $out"
