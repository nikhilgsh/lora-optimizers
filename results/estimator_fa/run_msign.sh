#!/bin/bash
# Post-msign gate on the genx allocation: one process per pair. usage: run_msign.sh <rows_dir> <tdir_n512> <out_dir> <small|big>
# small: the 8 attention pairs (both sides d <= 2048, 2 threads); big: the 6 MLP pairs (one side d = 8192, 6 threads).
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a92a7d97dfee22da5
cd $W
export PYTHONPATH=$W PYTHONUNBUFFERED=1
PY=~/miniforge3/envs/ffcv-pl/bin/python
mkdir -p $3
if [ "$4" = small ]; then mods="q_proj k_proj v_proj o_proj"; th=2; pre=self_attn; else mods="gate_proj up_proj down_proj"; th=6; pre=mlp; fi
pids=()
for L in 5 11; do for m in $mods; do
  nm=model.layers.$L.$pre.$m
  OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th OPENBLAS_NUM_THREADS=$th \
    $PY -u results/estimator_fa/score_msign.py $nm $1 $2 $3/$nm.json > $3/$nm.log 2>&1 &
  pids+=($!)
done; done
fail=0; for p in "${pids[@]}"; do wait $p || fail=$((fail+1)); done
echo "MSIGN_DONE $4 $(ls $3/*.json | wc -l) failed $fail"
