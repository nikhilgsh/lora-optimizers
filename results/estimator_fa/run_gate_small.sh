#!/bin/bash
# Gate only (U2 arms, no U3), d <= 2048 sides, estimator_fa.py and quad_theta.py, 2 BLAS threads (quad_theta 1) per process.
# usage: run_gate_small.sh <tdir/stepN...> <outdir_gate> <outdir_quad>
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a92a7d97dfee22da5
cd $W
export PYTHONPATH=$W PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=~/miniforge3/envs/ffcv-pl/bin/python
IN=$1; OG=$2; OQ=$3
mkdir -p $OG $OQ
pids=()
for f in $IN/model.*.pt; do
  b=$(basename $f .pt)
  [ $(stat -L -c %s $f) -ge 300000000 ] && continue        # skip d = 8192 sides
  $PY -u results/estimator_fa/estimator_fa.py side $f $IN/polon_state.pt $OG/$b.json --threads 2 --no_u3 > $OG/$b.log 2>&1 &
  pids+=($!)
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY -u results/estimator_fa/quad_theta.py $f $IN/polon_state.pt $OQ/$b.json > $OQ/$b.log 2>&1 &
  pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=$((fail+1)); done
echo "GATE_SMALL_DONE gate $(ls $OG/*.json | wc -l) quad $(ls $OQ/*.json | wc -l) failed $fail"
