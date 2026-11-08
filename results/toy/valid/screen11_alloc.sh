#!/bin/bash
# Screen 11 on alloc 7427408 (GPUs 0,1): seed replication (seeds 2, 3) of the R1-passing variant n0.125, both ranks per GPU.
# timeout: each step capped at 2400 s (one rank ~2.5 min on H100)
L=/mnt/home/nghosh/lora/results/toy/valid/launch_alloc.sh; O=/mnt/home/nghosh/lora/results/toy/valid
C="--opt polora --train_A --beta1 0.9 --batch 1024 --lr_min 1e-5 --lr_max 3e-2 --n_lr 22 --steps 2000 --evals 500,1000,2000 --alpha 0.5 --uninformative_top 1 --noise_std 0.125 --pq_probe --no_srank --diag_modes --ranks 16,256"
$L 0 s11_n0.125_s2 $O $C --seed 2 &
$L 1 s11_n0.125_s3 $O $C --seed 3 &
wait
