#!/bin/bash
# Drain a branch task list with one lora_playground.branch_driver process per visible GPU.
# Every process claims branches with mkdir <out_dir>/claims/<name>, so several allocations can run this
# script on the same out_dir at once; each process loads the model / data / compile once for all its branches.
#   usage: scripts/branch_drain.sh <out_dir> <train.py + branch_driver flags, without --out_dir>
#   e.g.   scripts/branch_drain.sh results/cbs2_adamw_drv $COMMON --grad_accum_steps 4 --eval_every 100000 \
#            --allow_multi_epoch --resume_override_lr --trunk <ckpt_step1000> --tasks tasks.txt \
#            --base_lr 1e-4 --cbs_steps 400 --drain_max_sec 5400
# Per-process stderr (setup timings, one summary line per branch) goes to <out_dir>/driver_<job>_gpu<i>.err.
set -eo pipefail
out=$1; shift
mkdir -p "$out"
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
else mapfile -t gpus < <(nvidia-smi --query-gpu=index --format=csv,noheader); fi
pids=()
for g in "${gpus[@]}"; do
  CUDA_VISIBLE_DEVICES=$g python -u -m lora_playground.branch_driver "$@" --out_dir "$out" \
    > "$out/driver_${SLURM_JOB_ID:-local}_gpu$g.out" 2> "$out/driver_${SLURM_JOB_ID:-local}_gpu$g.err" &
  pids+=($!)
  sleep 20   # stagger model loads
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
echo "branch_drain done (exit $rc)"
exit $rc
