#!/bin/bash
# Remaining d=8192 work on the GPU allocation (fp64 eigh ≈ 2.8 s at d=8192 on RTX PRO 6000).
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 DEV=cuda
O=/mnt/home/nghosh/lora/results/theta_onestep
REM=("model.layers.11.mlp.up_proj|B" "model.layers.5.mlp.gate_proj|B" "model.layers.5.mlp.up_proj|B")
python $O/onestep.py side $O/sides cuda "model.layers.11.mlp.gate_proj|B" "${REM[@]}" > $O/run_big_gpu.log 2>&1
python $O/truth_noise_check.py "${REM[@]}" > $O/truth_noise_big_gpu.log 2>&1
mapfile -t S < $O/big_sides.txt
python $O/shrink.py "model.layers.5.mlp.down_proj|A" "${S[@]}" > $O/shrink_big.log 2>&1
echo GPU_ALL_DONE
