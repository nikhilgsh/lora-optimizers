#!/bin/bash
# Alloc worker: dside_power_approx.py on the step-562 and step-1125 B128 one-sided Nystrom checkpoints, then release the allocation.
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a7d8cdd000106fff7
C=/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONPATH=$W OMP_NUM_THREADS=8
cd $W
mkdir -p results/dside_power_approx
for s in 562 1125; do
  /mnt/home/nghosh/miniforge3/envs/ffcv-pl/bin/python scripts/diag/dside_power_approx.py --ckpt $C/ckpt_step$s \
    --out results/dside_power_approx/s$s.json > results/dside_power_approx/s$s.log 2>&1 || echo "step $s failed" >> results/dside_power_approx/s$s.log
done
# release done by the session after the overlap run                                                                                         
