#!/bin/bash
# Fan out `toy.py nonlinear_h2`: one process per (config, rank), round-robin over visible GPUs. Arg 1: grid file,
# one line per config: "<name> <extra flags>" (argparse keeps the last occurrence, so extras override BASE).
# Output results/toy/fan/<name>_r<rank>.json; merge with merge.py.
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
NG=$(nvidia-smi -L | wc -l); i=0; mkdir -p results/toy/fan
BASE="--arch mlp --act tanh --loss ce --opt polora --d 1024 --K 1024 --lr_min 1e-3 --lr_max 1.0 --n_lr 19 --steps 2000 --batch 1024 --w0 0 --vscale 8 --dnorm 32 --alpha 1.5 --xalpha 1.0 --spec --seed 1"
while read -r name extra; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  for r in 16 256; do
    o=results/toy/fan/${name}_r${r}
    [[ -f $o.json ]] && continue
    CUDA_VISIBLE_DEVICES=$((i % NG)) python -u scripts/toy/toy.py nonlinear_h2 $BASE $extra --ranks $r --out $o.json > $o.log 2>&1 &
    i=$((i+1))
  done
done < "$1"
wait; echo "grid done: $(ls results/toy/fan/*.json | wc -l) json"
