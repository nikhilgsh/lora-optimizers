#!/bin/bash
# Screen 12 on alloc 7427408: meanflow (spectra-only) for the R1-passing instance (noise 0.125). The r256 PoLoRA ladder
# (22 rates 1e-5..3e-2, log-uniform) is split into two 11-rate chunks (GPUs 0,1) and merged afterwards; SGD-momentum
# meanflow per rank on GPUs 2,3. timeout: each step capped at 2400 s inside launch_alloc.sh
L=/mnt/home/nghosh/lora/results/toy/valid/launch_alloc.sh; O=/mnt/home/nghosh/lora/results/toy/valid/mf
C="--train_A --beta1 0.9 --batch 1024 --seed 1 --steps 2000 --evals 500,1000,2000 --alpha 0.5 --uninformative_top 1 --noise_std 0.125 --meanflow"
LO=$(python3 -c "print(1e-5*3000**(10/21))"); HI=$(python3 -c "print(1e-5*3000**(11/21))")
$L 0 mf_n0.125_r256_c1 $O --opt polora --lr_min 1e-5 --lr_max $LO --n_lr 11 --ranks 256 $C &
$L 1 mf_n0.125_r256_c2 $O --opt polora --lr_min $HI --lr_max 3e-2 --n_lr 11 --ranks 256 $C &
$L 2 mf_sgd_n0.125_r16  $O --opt sgd --lr_min 1e-3 --lr_max 3 --n_lr 22 --ranks 16 $C &
$L 3 mf_sgd_n0.125_r256 $O --opt sgd --lr_min 1e-3 --lr_max 3 --n_lr 22 --ranks 256 $C &
wait
