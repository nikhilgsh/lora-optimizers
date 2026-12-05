#!/bin/bash
# The four d = 8192 sides of results/reaudit/rerun.py (CPU only), one process per side, 8 threads each, on a genx node.
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
cd /mnt/home/nghosh/lora
for s in L11_down_proj_A L11_up_proj_B L3_down_proj_A L3_up_proj_B; do
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=. timeout 5400 \
    python results/reaudit/rerun.py results/reaudit/side $s > results/reaudit/big_$s.log 2>&1 &
done
wait
echo BIG_DONE
