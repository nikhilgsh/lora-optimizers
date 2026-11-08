#!/bin/bash
# Screen 1: regime gate (R1/R2) variants of F; PoLoRA beta1=0.9 batch 1024, ranks 16/256, T=2000 unless noted, seed 1
source ~/miniforge3/etc/profile.d/conda.sh; conda activate ffcv-pl
T=/mnt/home/nghosh/lora/scripts/toy/mse_lora_toy.py; O=/mnt/home/nghosh/lora/results/toy/valid
C="--opt polora --train_A --beta1 0.9 --batch 1024 --ranks 16,256 --lr_min 1e-5 --lr_max 3e-2 --n_lr 22 --pq_probe --no_srank --diag_modes --seed 1"
run(){ n=$1; shift; python $T $C "$@" --out $O/$n.json > $O/$n.log 2>&1; }
run s1_F       --steps 2000 --evals 500,1000,2000 --alpha 0.5 --noise_std 4 --uninformative_top 1 &
run s1_U64     --steps 2000 --evals 500,1000,2000 --alpha 0.5 --noise_std 4 --uninformative_top 64 &
run s1_U256    --steps 2000 --evals 500,1000,2000 --alpha 0.5 --noise_std 4 --uninformative_top 256 &
run s1_X2U16   --steps 2000 --evals 500,1000,2000 --alpha 0.5 --noise_std 4 --uninformative_top 16 --xalpha 2 &
run s1_X15U64  --steps 2000 --evals 500,1000,2000 --alpha 0.5 --noise_std 4 --uninformative_top 64 --xalpha 1.5 &
run s1_F_T8k   --steps 8000 --evals 2000,4000,8000 --alpha 0.5 --noise_std 4 --uninformative_top 1 &
wait
