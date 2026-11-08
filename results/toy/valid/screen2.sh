#!/bin/bash
# Screen 2: F with lower gradient noise (noise_std 1, 0.5, 0.25) -> raises signal/noise, predicted to raise x* = 2 rate T at eta*
source ~/miniforge3/etc/profile.d/conda.sh; conda activate ffcv-pl
T=/mnt/home/nghosh/lora/scripts/toy/mse_lora_toy.py; O=/mnt/home/nghosh/lora/results/toy/valid
C="--opt polora --train_A --beta1 0.9 --batch 1024 --ranks 16,256 --lr_min 1e-5 --lr_max 3e-2 --n_lr 22 --pq_probe --no_srank --diag_modes --seed 1 --steps 2000 --evals 500,1000,2000 --alpha 0.5 --uninformative_top 1"
run(){ n=$1; shift; python $T $C "$@" --out $O/$n.json > $O/$n.log 2>&1; }
run s2_n1    --noise_std 1 &
run s2_n0.5  --noise_std 0.5 &
run s2_n0.25 --noise_std 0.25 &
wait
