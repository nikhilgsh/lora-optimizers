#!/bin/bash
# hold-vs-balance CE toy: per B on its own GPU: sanity (T60) -> premise (T0-only) -> gate -> main batch
set -o pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONPATH=scripts/toy:. OMP_NUM_THREADS=4
L=results/lora_teacher_ce/hold_balance/logs; mkdir -p $L
S=scripts/toy/lora_teacher_ce_hold_balance.py
python scripts/toy/ce_rng_device_check.py > $L/fingerprint.txt 2>&1
one() {
  local g=$1 B=$2
  export CUDA_VISIBLE_DEVICES=$g
  python $S sanity $B 60 > $L/sanity_B$B.log 2>&1 || { echo "B$B SANITY FAIL" >> $L/status.txt; return; }
  python $S premise $B > $L/premise_B$B.log 2>&1 || { echo "B$B PREMISE CRASH" >> $L/status.txt; return; }
  ok=$(python - <<PY
import json
from lora_teacher_ce_hold_balance import families, best, SL, paired
r = [json.loads(l) for l in open("results/lora_teacher_ce/hold_balance/premise_B$B.jsonl")][-1]
fam, lin = families(r)
k = r["kl"]
nh = best(r, fam[("T0", 0.25)], SL["ALL"], None)[0][1]
n0 = best(r, fam[("T0", 0.0)], SL["ALL"], None)[0][1]
m, se, _ = paired(k[n0], k[nh])
print(int(m > 2 * se))
PY
)
  echo "B$B premise_ok=$ok" >> $L/status.txt
  [ "$ok" = 1 ] || return
  python $S run $B > $L/run_B$B.log 2>&1 && echo "B$B RUN DONE" >> $L/status.txt || echo "B$B RUN FAIL" >> $L/status.txt
}
one 0 128 &
one 1 16 &
wait
echo ALL_DONE >> $L/status.txt
