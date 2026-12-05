#!/bin/bash
# Runs for the c-slope gap readout (python scripts/toy/toy.py cslope): rank_noise toy, isotropic label noise, drain 1000
# steps at S/10, m/N probes. Seeds 0-2 of the T1000 / T1000_sgd / T1000_beta0 / T4000 configs already exist in
# results/toy/rank_floor/ (same code, reproduced bit-for-bit); this adds seeds 3-9 there and the new configs
# (T4000 sgd, xalpha 1.0, d 512) with seeds 0-9 under results/toy_cslope/runs/. 4 GPU processes at a time.
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /mnt/home/nghosh/lora
RF=results/toy/rank_floor; RC=results/toy_cslope/runs
COMMON="--noise_rank 0 --mN_probe --drain_steps 1000 --mode_split --device cuda"
jobs=()
for s in 3 4 5 6 7 8 9; do
  jobs+=("--steps 4000 --batches 16,1024 --seed $s --out $RF/T4000/k0_seed$s.json")
  jobs+=("--steps 1000 --batches 16,1024 --seed $s --out $RF/T1000/k0_seed$s.json")
  jobs+=("--steps 1000 --batches 16 --dir sgd --seed $s --out $RF/T1000_sgd/k0_seed$s.json")
  jobs+=("--steps 1000 --batches 16 --beta1 0.0 --seed $s --out $RF/T1000_beta0/k0_seed$s.json")
done
for s in 0 1 2 3 4 5 6 7 8 9; do
  jobs+=("--steps 4000 --batches 16 --dir sgd --seed $s --out $RC/T4000_sgd/k0_seed$s.json")
  jobs+=("--steps 4000 --batches 16 --xalpha 1.0 --seed $s --out $RC/T4000_xa1.0/k0_seed$s.json")
  jobs+=("--steps 4000 --batches 16 --d 512 --seed $s --out $RC/T4000_d512/k0_seed$s.json")
done
mkdir -p $RC/T4000_sgd $RC/T4000_xa1.0 $RC/T4000_d512
printf '%s\n' "${jobs[@]}" | xargs -P 4 -I{} sh -c \
  'out=$(echo "{}" | sed "s/.*--out //"); python -u scripts/toy/toy.py rank_noise '"$COMMON"' {} > ${out%.json}.log 2>&1 || echo "FAIL {}"'
n=$(ls $RF/T4000/k0_seed*.json $RF/T1000/k0_seed*.json $RF/T1000_sgd/k0_seed*.json $RF/T1000_beta0/k0_seed*.json \
      $RC/*/k0_seed*.json | wc -l)
echo "cslope runs: $n of 70 result files"
[ "$n" -eq 70 ]
