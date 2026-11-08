#!/bin/bash
# Screen 5 on alloc 7427408 (GPUs 0,1): flatter input spectrum (xalpha 0.5) so the A-factor step's input footprint is not
# much sharper than the B-factor step's (kills the kappa rise that gives p > 2), low noise (R1), low-rank teacher (R4).
# timeout: each step capped at 2400 s inside launch_alloc.sh
L=/mnt/home/nghosh/lora/results/toy/valid/launch_alloc.sh; O=/mnt/home/nghosh/lora/results/toy/valid
C="--opt polora --train_A --beta1 0.9 --batch 1024 --lr_min 1e-5 --lr_max 3e-2 --n_lr 22 --seed 1 --steps 2000 --evals 500,1000,2000 --alpha 0.5 --uninformative_top 1 --pq_probe --no_srank --diag_modes"
$L 0 s5_x05k8_n0.125_r16  $O $C --ranks 16  --noise_std 0.125 --xalpha 0.5 --teacher_k 8 --teacher_tail 0.1 &
$L 1 s5_x05k8_n0.125_r256 $O $C --ranks 256 --noise_std 0.125 --xalpha 0.5 --teacher_k 8 --teacher_tail 0.1 &
wait
