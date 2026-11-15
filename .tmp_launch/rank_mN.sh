#!/bin/bash
# rank_mN fan-out: noise rank {4, isotropic} x 3 seeds, batches 16,1024, with --mN_probe (m, N per S), concurrent on one GPU
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name --format=csv,noheader
pids=()
for k in 4 0; do for s in 0 1 2; do
  python -u scripts/toy/toy.py rank_noise --batches 16,1024 --mN_probe --noise_rank $k --seed $s \
    --out results/toy/rank_mN/k${k}_seed${s}.json > results/toy/rank_mN/k${k}_seed${s}.log 2>&1 &
  pids+=($!)
done; done
fail=0; for p in "${pids[@]}"; do wait $p || fail=$((fail+1)); done
n=$(ls results/toy/rank_mN/k*_seed*.json 2>/dev/null | wc -l)
echo "rank_mN: $n of 6 result files (12 (k,batch,seed) runs); $fail failed"
[ "$n" -eq 6 ] && [ "$fail" -eq 0 ]
