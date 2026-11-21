#!/bin/bash
# re-run the F20 fine_D4 r16 and r256 ladders (5 seeds, 22 lrs, T=2000) with the current deep-toy code on this GPU
cd /mnt/home/nghosh/lora && source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
for s in 1 2 3 4 5; do
  timeout 300 python scripts/toy/toy.py deep --depth 4 --ranks 16,256 --lr_min 0.003 --lr_max 0.15 --n_lr 22 --steps 2000 \
    --batch 1024 --evals 500,1000 --seed $s --out results/toy/layer_step/ladder_D4_s${s}.json > results/toy/layer_step/ladder_D4_s${s}.log 2>&1 || echo FAIL $s
  grep -h "^r" results/toy/layer_step/ladder_D4_s${s}.log
done
