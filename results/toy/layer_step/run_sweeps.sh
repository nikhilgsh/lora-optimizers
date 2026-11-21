#!/bin/bash
# stage-2 sweeps: layer j=0, m in {1/4,1/2,1,2,4} x S in {S*,2S*} x noise {off, sigma}; per rank, seed, sigma (one batched run each)
cd /mnt/home/nghosh/lora && source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
for r in 16 256; do for sg in 1e-3 1e-2; do for s in 1 2 3; do
  timeout 400 python scripts/toy/toy.py layer_step sweep --rank $r --seed $s --layer 0 --sigma $sg \
    --stage1 results/toy/layer_step/stage1_s0only.json --out results/toy/layer_step/sweep_r${r}_sg${sg}_s${s}.json \
    > results/toy/layer_step/sweep_r${r}_sg${sg}_s${s}.log 2>&1 || echo "FAIL r$r sg$sg s$s"
  grep -h wall results/toy/layer_step/sweep_r${r}_sg${sg}_s${s}.log
done; done; done
echo ALLDONE
