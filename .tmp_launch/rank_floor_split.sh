#!/bin/bash
# Floor-law test (sstar_rank_invariance.md eq. 3 / assumption A6) in the rank_noise toy at horizon T=$1:
# k in {4, iso} x seeds 0-2, batches 16 and 1024, drain 1000 steps at S/10, per-curvature-band floor and N
set -eo pipefail
T=$1; KS=${2:-"4 0"}   # optional second arg: noise ranks to run (to split one horizon over two GPUs)
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
O=/mnt/home/nghosh/lora/results/toy/rank_floor/T$T; mkdir -p $O
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /mnt/home/nghosh/lora
pids=()
for k in $KS; do for s in 0 1 2; do
  python -u scripts/toy/toy.py rank_noise --noise_rank $k --seed $s --batches 16,1024 --steps $T --mN_probe \
    --drain_steps 1000 --mode_split --out $O/k${k}_seed${s}.json > $O/k${k}_seed${s}.log 2>&1 &
  pids+=($!)
done; done
fail=0; for p in "${pids[@]}"; do wait $p || fail=$((fail+1)); done
want=$(( $(echo $KS | wc -w) * 3 )); n=0; for k in $KS; do n=$(( n + $(ls $O/k${k}_seed*.json 2>/dev/null | wc -l) )); done
echo "rank_floor T=$T k=[$KS]: $n of $want result files; $fail failed"
[ "$n" -eq "$want" ] && [ "$fail" -eq 0 ]
