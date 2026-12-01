#!/bin/bash
# Convergence rerun of run_tv.sh for one curvature ($1 = a3 | pl): same 42 stratified sides of fx_s4500_cand, L-BFGS cap
# 6000 (was 1000). 12 side processes x 8 numba threads; resumable (finished sides live in parts_s4500_cand_$1_conv/).
set -eo pipefail
C=$1
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=8
D=/mnt/home/nghosh/lora/results/theta_realcheck
rc=0
python $D/tv_real_conv.py 4500 cand $C --sides strat3 --K 5,10 --procs 12 --threads 8 --maxiter 6000 --tag _conv \
    >> $D/logs/tv_${C}_conv.log 2>&1 || rc=$?
echo "TV_CONV_DONE rc=$rc" > $D/logs/tv_${C}_conv.done
exit $rc
