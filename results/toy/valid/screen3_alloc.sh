#!/bin/bash
# Screen 3 on alloc 7427408: toy noise_std 0.125 per rank; meanflow (no-sampling prediction) for F and noise 0.5
# timeout: each step capped at 2400 s inside launch_alloc.sh
L=/mnt/home/nghosh/lora/results/toy/valid/launch_alloc.sh; O=/mnt/home/nghosh/lora/results/toy/valid
C="--opt polora --train_A --beta1 0.9 --batch 1024 --lr_min 1e-5 --lr_max 3e-2 --n_lr 22 --seed 1 --steps 2000 --evals 500,1000,2000 --alpha 0.5 --uninformative_top 1"
$L 0 s3_n0.125_r16  $O $C --ranks 16  --noise_std 0.125 --pq_probe --no_srank --diag_modes &
$L 1 s3_n0.125_r256 $O $C --ranks 256 --noise_std 0.125 --pq_probe --no_srank --diag_modes &
$L 2 mf_F           $O/mf $C --ranks 16,256 --noise_std 4 --meanflow &
$L 3 mf_n0.5        $O/mf $C --ranks 16,256 --noise_std 0.5 --meanflow &
wait
