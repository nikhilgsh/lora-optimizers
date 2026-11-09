#!/bin/bash
# Fan out deep_sstar_toy.py: one process per (config, rank), round-robin over visible GPUs. Arg 1: grid file,
# one line per config: "<name> <extra flags>" (argparse keeps the last occurrence, so extras override BASE).
# Output results/toy/fan/<name>_r<rank>.json; merge with merge.py.
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
NG=$(nvidia-smi -L | wc -l); i=0; mkdir -p results/toy/fan
BASE="--seed 1"
while read -r name extra; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  for r in 16 256; do
    o=results/toy/fan/${name}_r${r}
    [[ -f $o.json ]] && continue
    CUDA_VISIBLE_DEVICES=$((i % NG)) python -u scripts/toy/deep_sstar_toy.py $BASE $extra --ranks $r --out $o.json > $o.log 2>&1 &
    i=$((i+1))
  done
done < "$1"
wait; echo "grid done: $(ls results/toy/fan/*.json | wc -l) json"
