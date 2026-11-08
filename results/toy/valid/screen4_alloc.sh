#!/bin/bash
# Screen 4 on alloc 7427408 (GPUs 0,1): low noise (passes R1) + low-rank teacher (k=8 equal top singular values, 10% power-law
# tail) so rank buys little (R4); per-rank steps. timeout: each step capped at 2400 s inside launch_alloc.sh
L=/mnt/home/nghosh/lora/results/toy/valid/launch_alloc.sh; O=/mnt/home/nghosh/lora/results/toy/valid
C="--opt polora --train_A --beta1 0.9 --batch 1024 --lr_min 1e-5 --lr_max 3e-2 --n_lr 22 --seed 1 --steps 2000 --evals 500,1000,2000 --alpha 0.5 --uninformative_top 1 --pq_probe --no_srank --diag_modes"
$L 0 s4_k8_n0.125_r16  $O $C --ranks 16  --noise_std 0.125 --teacher_k 8 --teacher_tail 0.1 &
$L 1 s4_k8_n0.125_r256 $O $C --ranks 256 --noise_std 0.125 --teacher_k 8 --teacher_tail 0.1 &
wait
