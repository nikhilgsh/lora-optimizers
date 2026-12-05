#!/bin/bash
# Runs mc.py on the five sides, one process each (timeout 900 s each), then the summary.
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
D=/mnt/home/nghosh/lora/results/msign_mc
for s in L3_v_proj_B L3_q_proj_A L3_q_proj_B L3_down_proj_A L3_up_proj_B; do
  timeout 900 python $D/mc.py run $s > $D/$s.log 2>&1
done
timeout 900 python $D/mc.py summary > $D/summary.log 2>&1
