#!/bin/bash
# Part 1 worker: time-varying vs fixed-shape optimum on 42 stratified sides of fx_s4500_cand, a3 and pl curvature.
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
D=/mnt/home/nghosh/lora/results/theta_realcheck
python $D/tv_real.py 4500 cand a3 --sides strat3 --K 5,10 --procs 32 --maxiter 1000 > $D/logs/tv_a3.log 2>&1 &
python $D/tv_real.py 4500 cand pl --sides strat3 --K 5,10 --procs 32 --maxiter 1000 > $D/logs/tv_pl.log 2>&1 &
wait
echo TV_ALL_DONE > $D/logs/tv.done
