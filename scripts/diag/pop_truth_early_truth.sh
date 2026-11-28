#!/bin/bash
# One truth block for scripts/diag/pop_truth_early.py: the step-8000 generator unchanged (scripts/diag/head_block_score.py
# gpu -> dside_kl_fit.gpu_pass; /mnt/home/nghosh/.tmp_scripts/oracle/t8000.sh is the step-8000 launch), at one early
# checkpoint, on one contiguous block of the train split. A truth PASS is one or more blocks merged (dside_kl_fit.merge).
#   usage: pop_truth_early_truth.sh <code dir> <ckpt_stepN dir> <acc_out .pt> <data_offset> <n_draws> <log>
code=$1; ck=$2; out=$3; off=$4; n=$5; log=$6
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONPATH=$code PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
unset LORA_DUMP_STREAM_SIDES LORA_DUMP_STREAM_UNTIL
mkdir -p "$(dirname "$out")" "$(dirname "$log")"
rc=0
(cd "$code" && timeout 3000 python -u scripts/diag/head_block_score.py gpu --ckpt "$ck" --acc_out "$out" \
    --n_draws "$n" --data_offset "$off" > "$log" 2>&1) || rc=$?
echo "TRUTH_EXIT $rc $out"
