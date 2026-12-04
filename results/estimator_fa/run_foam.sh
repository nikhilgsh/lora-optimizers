#!/bin/bash
# foam_theta.py over sides on the genx allocation. usage: run_foam.sh dense <tdir> <out>      (all 28 sides)
#                                                       run_foam.sh struct <tdir> <out> <tauF> <tau2> [small|big]
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a92a7d97dfee22da5
cd $W
export PYTHONPATH=$W PYTHONUNBUFFERED=1
PY=~/miniforge3/envs/ffcv-pl/bin/python
mode=$1; IN=$2; OUT=$3
mkdir -p $OUT
pids=()
for f in $IN/model.*.pt; do
  b=$(basename $f .pt)
  big=0; [ $(stat -L -c %s $f) -ge 300000000 ] && big=1
  if [ "$mode" = struct ]; then
    [ "$6" = small ] && [ $big = 1 ] && continue
    [ "$6" = big ] && [ $big = 0 ] && continue
  fi
  th=$([ $big = 1 ] && echo 4 || echo 2)
  OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th OPENBLAS_NUM_THREADS=$th \
    $PY -u results/estimator_fa/foam_theta.py $mode $f $OUT/$b.json ${4:-} ${5:-} > $OUT/$b.log 2>&1 &
  pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=$((fail+1)); done
echo "FOAM_${mode}_DONE $(ls $OUT/*.json | wc -l) failed $fail"
