#!/bin/bash
# usage: run_screen.sh <tag> <seeds> <max_parallel> name=set [name=set ...]   (set: comma list of deep-toy key=val; extra ladder flags after '|')
# PROFILED: results/toy/layer_calib/timing_bw.json (93 s per seed, r16+r256, 24 lrs, T2000+500 drain, RTX PRO 6000)
cd /mnt/home/nghosh/lora && source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
tag=$1; seeds=$2; par=$3; shift 3
mkdir -p results/toy/layer_calib/$tag
for spec in "$@"; do
  name=${spec%%=*}; rest=${spec#*=}; set_=${rest%%|*}; extra=""; [[ "$rest" == *"|"* ]] && extra=${rest#*|}
  while [ $(jobs -r | wc -l) -ge $par ]; do sleep 2; done
  timeout 2400 python scripts/toy/toy.py layer_calib ladder --set "$set_" --ranks 16,256 --seeds $seeds --lr_min 0.003 --lr_max 0.25 \
    --n_lr 24 $extra --out results/toy/layer_calib/$tag/$name.json > results/toy/layer_calib/$tag/$name.log 2>&1 &
done
wait; echo done
