#!/bin/bash
# Screen 10 on alloc 7427408 (GPUs 2,3, after the F / n0.5 meanflow steps): meanflow (no-sampling, spectra-only) prediction
# for the R1-passing instance (noise 0.125) per rank, PoLoRA and SGD-momentum. timeout 2400 s per step.
L=/mnt/home/nghosh/lora/results/toy/valid/launch_alloc.sh; O=/mnt/home/nghosh/lora/results/toy/valid/mf
C="--train_A --beta1 0.9 --batch 1024 --n_lr 22 --seed 1 --steps 2000 --evals 500,1000,2000 --alpha 0.5 --uninformative_top 1 --noise_std 0.125 --meanflow"
( $L 2 mf_n0.125_r16 $O --opt polora --lr_min 1e-5 --lr_max 3e-2 --ranks 16 $C; $L 2 mf_sgd_n0.125 $O --opt sgd --lr_min 1e-3 --lr_max 3 --ranks 16,256 $C ) &
$L 3 mf_n0.125_r256 $O --opt polora --lr_min 1e-5 --lr_max 3e-2 --ranks 256 $C &
wait
