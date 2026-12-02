#!/bin/bash
# eff_gain.sh <gpu>: the 8 eff_gain units in sequence on one GPU (shares it with an SLQ unit; ~3-5 min each)
D=/mnt/home/nghosh/lora/results/matched_states
for st in 2000 4500 7000 8500; do
  bash $D/run_gain.sh $1 polon $st th1e-08 0
  bash $D/run_gain.sh $1 d8 $st th0.0001 0
done > $D/logs/eff_gain_runner.log 2>&1
