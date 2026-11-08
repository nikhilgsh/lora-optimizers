#!/bin/bash
# Screen 7 on alloc 7427408 (GPUs 0,1): R1-passing low noise (0.125) with a steeper teacher spectrum (alpha 1.0: reducible loss
# concentrated in few directions, so rank buys less) . timeout: each step capped at 2400 s inside launch_alloc.sh
L=/mnt/home/nghosh/lora/results/toy/valid/launch_alloc.sh; O=/mnt/home/nghosh/lora/results/toy/valid
C="--opt polora --train_A --beta1 0.9 --batch 1024 --lr_min 1e-5 --lr_max 3e-2 --n_lr 22 --seed 1 --steps 2000 --evals 500,1000,2000 --uninformative_top 1 --pq_probe --no_srank --diag_modes"
$L 0 s7_a1_n0.125_r16  $O $C --ranks 16  --noise_std 0.125 --alpha 1.0 &
$L 1 s7_a1_n0.125_r256 $O $C --ranks 256 --noise_std 0.125 --alpha 1.0 &
wait
