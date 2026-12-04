#!/bin/bash
# quad_theta.py (Quad, QuadM, θ-argmins) on the genx allocation: one process per side (d = 8192 sides get 6 BLAS threads, others 1).
# usage: run_cpu.sh <tdir/stepN> <outdir> [extra args for estimator_fa.py side, e.g. --c_ref 0.07]
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a92a7d97dfee22da5
cd $W
export PYTHONPATH=$W PYTHONUNBUFFERED=1
PY=~/miniforge3/envs/ffcv-pl/bin/python
IN=$1; OUT=$2; shift 2
mkdir -p $OUT
ST=$IN/polon_state.pt; [ -f $ST ] || ST=-
pids=()
for f in $IN/model.*.pt; do
  b=$(basename $f .pt)
  [ -f $OUT/$b.json ] && continue
  sz=$(stat -L -c %s $f)
  th=1; [ "$sz" -ge 300000000 ] && th=6          # d = 8192 sides (>= 2 x 8192² fp32)
  OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th OPENBLAS_NUM_THREADS=$th \
    $PY -u results/estimator_fa/quad_theta.py $f $ST $OUT/$b.json > $OUT/$b.log 2>&1 &
  pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=$((fail+1)); done
n=$(ls $OUT/model.*.json | wc -l); echo "QUAD_SIDES_DONE $n failed_procs $fail"
