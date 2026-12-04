#!/bin/bash
# Wait for both step-562 capture parts, merge them (n = 512 per half), then run the d <= 2048 gate on the genx node.
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a92a7d97dfee22da5
L=$W/results/estimator_fa/logs
TD=/mnt/ceph/users/nghosh/estimator_fa_T
until grep -q GPU_CAPTURE_OK $L/gpu_capture_ckpt_step562_p0.log && grep -q GPU_CAPTURE_OK $L/gpu_capture_ckpt_step562_p1.log; do
  if grep -qE "Traceback|Error" $L/gpu_capture_ckpt_step562_p0.log $L/gpu_capture_ckpt_step562_p1.log; then echo CAPTURE_FAILED; exit 1; fi
  sleep 15
done
timeout 3000 srun --jobid=7612108 --overlap bash -c "cd $W && PYTHONPATH=$W ~/miniforge3/envs/ffcv-pl/bin/python results/estimator_fa/merge_parts.py $TD/step562_n512 $TD/step562_p0 $TD/step562_p1 && bash results/estimator_fa/run_gate_small.sh $TD/step562_n512 $TD/rows/g562_n512 $TD/rows/q562_n512"
