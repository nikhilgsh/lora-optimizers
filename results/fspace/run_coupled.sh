#!/bin/bash
# genx worker: coupled-model lr/Y_theta scan and unrestricted oracle in parallel, 16 threads each (CPU only, no HF model)
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
D=results/fspace
python $D/coupled_scan.py 16 > $D/coupled_scan.log 2>&1 &
python $D/coupled_oracle.py 16 > $D/coupled_oracle.log 2>&1 &
wait
grep -c "_DONE" $D/coupled_scan.log $D/coupled_oracle.log
