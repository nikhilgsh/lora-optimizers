#!/bin/bash
# meanflow r256 for the R1-passing instance (noise 0.125) on the workstation, rates k = 8..16 of the 22-point toy ladder
# (1e-5 * 3000^(k/21)), which bracket the measured eta* = 3e-3. timeout 2400 s.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate ffcv-pl
LO=$(python3 -c "print(1e-5*3000**(8/21))"); HI=$(python3 -c "print(1e-5*3000**(16/21))")
timeout 2400 python /mnt/home/nghosh/lora/scripts/toy/mse_lora_toy.py --opt polora --train_A --beta1 0.9 --batch 1024 --seed 1 --steps 2000 --evals 500,1000,2000 --alpha 0.5 --uninformative_top 1 --noise_std 0.125 --meanflow --ranks 256 --lr_min $LO --lr_max $HI --n_lr 9 --out mf/mf_n0.125_r256_k8to16.json > mf/mf_n0.125_r256_k8to16.log 2>&1
