#!/bin/bash
# rerun of the rank_noise fan-out from the COMMITTED worktree (the 16:45 run imported a half-edited toy library):
# 3 noise ranks x 3 seeds, concurrent on one GPU; batches 16, 1024, inf; ranks 4-64; with --mN_probe off (as the original)
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
W=/mnt/home/nghosh/lora/.claude/worktrees/headcheck
O=/mnt/home/nghosh/lora/results/toy/rank_noise_clean; mkdir -p $O
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$W
cd $W
pids=()
for k in 4 16 0; do for s in 0 1 2; do
  python -u -c "import sys; from lora_playground.toy.experiments.rank_noise import main; main(sys.argv[1:])" \
    --noise_rank $k --seed $s --out $O/k${k}_seed${s}.json > $O/k${k}_seed${s}.log 2>&1 &
  pids+=($!)
done; done
fail=0; for p in "${pids[@]}"; do wait $p || fail=$((fail+1)); done
n=$(ls $O/k*_seed*.json 2>/dev/null | wc -l)
echo "rank_noise_clean: $n of 9 result files; $fail failed"
[ "$n" -eq 9 ] && [ "$fail" -eq 0 ]
