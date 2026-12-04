#!/bin/bash
# Wait for the 4 step-281 capture parts, merge (n = 256 per half), run the stale gate on the 8 attention pairs (genx).
# usage: chain_281.sh <genx job id>
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a92a7d97dfee22da5
L=$W/results/estimator_fa/logs
TD=/mnt/ceph/users/nghosh/estimator_fa_T
until [ $(cat $L/gpu_capture_ckpt_step281_p[0-3].log 2>/dev/null | grep -c GPU_CAPTURE_OK) -ge 4 ]; do
  if grep -qE "Traceback|Error" $L/gpu_capture_ckpt_step281_p[0-3].log 2>/dev/null; then echo CAPTURE_FAILED; exit 1; fi
  sleep 15
done
timeout 3000 srun --jobid=$1 --overlap bash -c "cd $W && PYTHONPATH=$W ~/miniforge3/envs/ffcv-pl/bin/python results/estimator_fa/merge_parts.py $TD/step281_n256 $TD/step281_p0 $TD/step281_p1 $TD/step281_p2 $TD/step281_p3 && TH=8 bash results/estimator_fa/run_stale.sh $TD/step281_n256 $TD/step562_n512 $TD/rows562_seed21 $TD/rows/stale281"
