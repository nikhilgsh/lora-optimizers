#!/bin/bash
# /mnt/home/nghosh/.tmp_scripts/dgf_short.sh with the code of this worktree: coh_short.sh <tag> <halt step> [extra flags]
# (cleaned polon recipe via .tmp_launch/polon_clean/arm.sh, no checkpoints, eval every 100, logs results/dmm_short/<tag>.out)
tag=$1; halt=$2; shift 2
WT=/mnt/home/nghosh/lora/.claude/worktrees/agent-a1c3f3a9889ae1c9d
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
mkdir -p /mnt/home/nghosh/lora/results/dmm_short
rc=0
timeout "${DGF_TIMEOUT:-3000}" bash /mnt/home/nghosh/lora/.tmp_launch/polon_clean/arm.sh "$tag" "$WT" none \
    --data_dir /mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32 \
    --halt_after_step "$halt" --eval_every 100 "$@" \
    > /mnt/home/nghosh/lora/results/dmm_short/$tag.out 2> /mnt/home/nghosh/lora/results/dmm_short/$tag.err || rc=$?
echo "SHORT_EXIT $tag $rc"
