#!/bin/bash
# Screen 6 on the workstation card: teacher removed from Sigma's top-64 directions (reducible loss in low-curvature modes),
# low noise so it is learnable; prediction: A rotates toward the low-lam teacher directions faster at larger eta, so the
# B-step's curvature footprint falls with eta (p < 2). timeout 2400 s per run.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate ffcv-pl
T=/mnt/home/nghosh/lora/scripts/toy/mse_lora_toy.py; O=/mnt/home/nghosh/lora/results/toy/valid
C="--opt polora --train_A --beta1 0.9 --batch 1024 --lr_min 1e-5 --lr_max 3e-2 --n_lr 22 --seed 1 --steps 2000 --evals 500,1000,2000 --alpha 0.5 --pq_probe --no_srank --diag_modes"
timeout 2400 python $T $C --ranks 16  --noise_std 0.0625 --uninformative_top 64 --out $O/s6_U64_n0.0625_r16.json  > $O/s6_U64_n0.0625_r16.log 2>&1 &
timeout 2400 python $T $C --ranks 256 --noise_std 0.0625 --uninformative_top 64 --out $O/s6_U64_n0.0625_r256.json > $O/s6_U64_n0.0625_r256.log 2>&1 &
wait
