#!/bin/bash
# fd_rho.py over the d<=2048 sides (all sides with "all"). usage: run_fd.sh <tdir> <out> [all]
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a92a7d97dfee22da5
cd $W
export PYTHONPATH=$W
mkdir -p $2
pids=()
for f in $1/model.*.pt; do
  big=0; [ $(stat -L -c %s $f) -ge 300000000 ] && big=1
  [ "$3" != all ] && [ $big = 1 ] && continue
  th=$([ $big = 1 ] && echo 6 || echo 2)
  OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th ~/miniforge3/envs/ffcv-pl/bin/python results/estimator_fa/fd_rho.py \
    $f $2/$(basename $f .pt).json > /dev/null 2>&1 &
  pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=$((fail+1)); done
echo "FD_DONE failed $fail"
