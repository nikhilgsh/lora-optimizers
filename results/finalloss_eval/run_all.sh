#!/bin/bash
# Runs fl.py on all 8 states in parallel (8 numba threads each), then writes run_all.done.
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
D=/mnt/home/nghosh/lora/results/finalloss_eval
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pids=()
for s in 2000 4500 7500 8500; do for arm in cand l1; do
  python $D/fl.py $s $arm --threads 8 > $D/logs/run_s${s}_${arm}.out 2>&1 &
  pids+=($!)
done; done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
n=$(ls $D/fl_s*_{cand,l1}.json 2>/dev/null | grep -vc sub || true)
echo "rc=$rc json_count=$n" > $D/run_all.done
