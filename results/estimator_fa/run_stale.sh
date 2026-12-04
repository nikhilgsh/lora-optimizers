#!/bin/bash
# Stale-metric gate (score_stale.py), the 8 attention pairs (all sides d <= 2048), one process per pair, 1 BLAS thread
# (8 cores of the GPU allocation). usage: run_stale.sh <tdir_281> <tdir_562_n512> <rows_562> <out>
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a92a7d97dfee22da5
cd $W
export PYTHONPATH=$W PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${TH:-1} MKL_NUM_THREADS=${TH:-1} OPENBLAS_NUM_THREADS=${TH:-1}
PY=~/miniforge3/envs/ffcv-pl/bin/python
mkdir -p $4
pids=()
for L in 5 11; do for m in q_proj k_proj v_proj o_proj; do
  nm=model.layers.$L.self_attn.$m
  $PY -u results/estimator_fa/score_stale.py $nm $1 $2 $3 $4/$nm.json > $4/$nm.log 2>&1 &
  pids+=($!)
done; done
fail=0; for p in "${pids[@]}"; do wait $p || fail=$((fail+1)); done
echo "STALE_DONE $(ls $4/*.json | wc -l) failed $fail"
