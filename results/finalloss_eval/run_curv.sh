#!/bin/bash
# Measured-curvature variants (pl, plr, plbr) at the test-1 states, 12 processes x 5 numba threads; writes run_curv.done.
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
D=/mnt/home/nghosh/lora/results/finalloss_eval
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pids=()
for c in pl plr plbr; do for s in 2000 4500; do for arm in cand l1; do
  python $D/fl.py $s $arm --threads 5 --curv $c > $D/logs/run_s${s}_${arm}_${c}.out 2>&1 &
  pids+=($!)
done; done; done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
n=$(ls $D/fl_s*_{cand,l1}_{pl,plr,plbr}.json 2>/dev/null | wc -l)
echo "rc=$rc json_count=$n" > $D/run_curv.done
