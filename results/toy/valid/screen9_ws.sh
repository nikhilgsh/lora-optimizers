#!/bin/bash
# Screen 9b (grid 1e-3..3; 9 hit the 0.1 edge) on the workstation card: R5 control -- SGD with EMA momentum (beta1 0.9) on the R1-passing instance (noise 0.125).
# timeout 2400 s per run.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate ffcv-pl
T=/mnt/home/nghosh/lora/scripts/toy/mse_lora_toy.py; O=/mnt/home/nghosh/lora/results/toy/valid
C="--opt sgd --train_A --beta1 0.9 --batch 1024 --lr_min 1e-3 --lr_max 3 --n_lr 22 --seed 1 --steps 2000 --evals 500,1000,2000 --alpha 0.5 --uninformative_top 1 --noise_std 0.125 --pq_probe --no_srank --diag_modes"
timeout 2400 python $T $C --ranks 16  --out $O/s9b_sgd_n0.125_r16.json  > $O/s9b_sgd_n0.125_r16.log 2>&1 &
timeout 2400 python $T $C --ranks 256 --out $O/s9b_sgd_n0.125_r256.json > $O/s9b_sgd_n0.125_r256.log 2>&1 &
wait
