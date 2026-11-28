#!/bin/bash
# Training run for scripts/diag/pop_truth_early.py: the tuned B16 polon arm with --lowrank_refresh_warmup, halted at
# step 400, checkpoints at steps 100/200/300/400 and the d-side rows of 20 sides for steps 1..400 (bf16, ~15 GB) so the
# sample EMA and the population truth sit on ONE trajectory.
#   usage: pop_truth_early_run.sh <code dir> <ckpt dir> <rows dir> <log prefix>
code=$1; ck=$2; rows=$3; log=$4
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export LORA_DUMP_STREAM_UNTIL=400 LORA_DUMP_STREAM_DTYPE=bf16
export LORA_DUMP_STREAM_SIDES=3.up_proj.B,3.gate_proj.B,3.down_proj.A,3.q_proj.B,3.o_proj.B,3.down_proj.B,3.q_proj.A,3.up_proj.A,3.v_proj.B,3.k_proj.B,11.up_proj.B,11.gate_proj.B,11.down_proj.A,11.q_proj.B,11.o_proj.B,11.down_proj.B,11.q_proj.A,11.up_proj.A,11.v_proj.B,11.k_proj.B
mkdir -p "$(dirname "$log")" "$rows"
rc=0
timeout 2700 bash /mnt/home/nghosh/lora/.tmp_launch/dmm0/arm.sh polon "$code" "$ck" \
    --checkpoint_every 100 --checkpoint_keep_last 10 --halt_after_step 400 --lowrank_refresh_warmup --eval_every 100 \
    --dump_stream_dir "$rows" > "$log.out" 2> "$log.err" || rc=$?
echo "TRAIN_EXIT $rc"
