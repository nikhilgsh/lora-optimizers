#!/bin/bash
# usage: run_stageb.sh <ladder.json> <rank> <tag> <m_list> [seeds]
# PROFILED: results/toy/layer_calib/timing_bw.json (93 s per seed for 2x24 slots, RTX PRO 6000); stage B = 36 slots, r16
cd /mnt/home/nghosh/lora && source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
lad=$1; r=$2; tag=$3; m=$4; seeds=${5:-1 2 3}
mkdir -p results/toy/layer_calib/stageb
for s in $seeds; do
  timeout 1200 python scripts/toy/toy.py layer_calib stageb --ladder $lad --rank $r --seed $s --m $m ${LAYER:+--layer $LAYER} \
    --out results/toy/layer_calib/stageb/${tag}_r${r}_s${s}.json > results/toy/layer_calib/stageb/${tag}_r${r}_s${s}.log 2>&1 &
done
wait; echo done
