#!/bin/bash
# Link-by-link test of sstar_rank_invariance.md eqs. (3)-(5) in the rank_noise toy.
# step 0: flags-off equivalence vs the committed worktree (headcheck); step 1: k in {4, iso} x seeds 0-2, batches 16 and 1024,
# with --mN_probe (m, N at the iterate), --avg_probe (EMA-0.99 weights) and --drain_steps 200 (drained weights, m and N there)
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
W=/mnt/home/nghosh/lora/.claude/worktrees/headcheck
O=/mnt/home/nghosh/lora/results/toy/rank_chain; mkdir -p $O/eq
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
F="--d 128 --ranks 4,16 --steps 200 --n_S 7 --probe_every 50 --n_probe 4 --noise_rank 4 --batches 16"
(cd $W && PYTHONPATH=$W python -c "import sys; from lora_playground.toy.experiments.rank_noise import main; main(sys.argv[1:])" $F --out $O/eq/old.json)
cd /mnt/home/nghosh/lora
python scripts/toy/toy.py rank_noise $F --out $O/eq/new.json
O=$O python - <<'PY'
import json, os
O = os.environ["O"]; a = json.load(open(f"{O}/eq/old.json")); b = json.load(open(f"{O}/eq/new.json"))
a["args"].pop("out"); b["args"].pop("out")
assert a == b, "flags-off output differs from committed code"
print("equivalence: flags-off output identical to committed code")
PY
pids=()
for k in 4 0; do for s in 0 1 2; do
  python -u scripts/toy/toy.py rank_noise --noise_rank $k --seed $s --batches 16,1024 --mN_probe --avg_probe --drain_steps 200 \
    --out $O/k${k}_seed${s}.json > $O/k${k}_seed${s}.log 2>&1 &
  pids+=($!)
done; done
fail=0; for p in "${pids[@]}"; do wait $p || fail=$((fail+1)); done
n=$(ls $O/k*_seed*.json 2>/dev/null | wc -l)
echo "rank_chain: $n of 6 result files; $fail failed"
[ "$n" -eq 6 ] && [ "$fail" -eq 0 ]
