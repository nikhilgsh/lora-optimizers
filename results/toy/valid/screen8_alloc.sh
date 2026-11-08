#!/bin/bash
# Screen 8 on alloc 7427408 (GPUs 0,1): the R1-passing variant (noise_std 0.125) at horizon T = 8000 -- does p or the
# rank ratio of S* change with T, and how does S* drift with T. timeout: each step capped at 2400 s (T2000 took ~2.5 min/rank)
L=/mnt/home/nghosh/lora/results/toy/valid/launch_alloc.sh; O=/mnt/home/nghosh/lora/results/toy/valid
C="--opt polora --train_A --beta1 0.9 --batch 1024 --lr_min 1e-5 --lr_max 3e-2 --n_lr 22 --seed 1 --steps 8000 --evals 1000,2000,4000,8000 --alpha 0.5 --uninformative_top 1 --pq_probe --no_srank --diag_modes --diag_every 40"
$L 0 s8_n0.125_T8k_r16  $O $C --ranks 16  --noise_std 0.125 &
$L 1 s8_n0.125_T8k_r256 $O $C --ranks 256 --noise_std 0.125 &
wait
