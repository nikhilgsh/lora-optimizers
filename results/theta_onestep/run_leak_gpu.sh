#!/bin/bash
# d=8192 leakage sides on the GPU allocation.
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 DEV=cuda
O=/mnt/home/nghosh/lora/results/theta_onestep
mapfile -t S < $O/big_sides.txt
python $O/leak.py "model.layers.5.mlp.down_proj|A" "${S[@]}" > $O/leak_big.log 2>&1
echo LEAK_GPU_DONE
