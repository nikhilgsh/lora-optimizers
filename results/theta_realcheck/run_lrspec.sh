#!/bin/bash
# Part 2 worker: tracker-T spectra at peak lr 0.08 / 0.12 / 0.19, steps 500..2000, one process (one GPU), then analysis.
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
D=/mnt/home/nghosh/lora/results/theta_realcheck
for L in 0.08 0.12 0.19; do python $D/lr_spectra.py $L 500,1000,1500,2000 > $D/logs/lrspec_$L.log 2>&1; done
python $D/validate_spec.py > $D/logs/validate_spec.log 2>&1
python $D/lr_analyze.py > $D/logs/lr_analyze.log 2>&1
echo LRSPEC_ALL_DONE > $D/logs/lrspec.done
