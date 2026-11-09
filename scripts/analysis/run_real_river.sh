#!/bin/bash
# Fan out real_river_loss.py: one (rank, pair) per GPU on the current allocation.
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
i=0
for r in 16 256; do for p in 0-1 1-2; do
  CUDA_VISIBLE_DEVICES=$i timeout 3000 python scripts/analysis/real_river_loss.py --n_batches 48 --ranks $r --pairs $p --out results/real_river/r${r}_p${p}.json > results/real_river/r${r}_p${p}.log 2>&1 &
  i=$((i+1))
done; done
wait; echo "real river done: $(ls results/real_river/*.json | wc -l) json"
