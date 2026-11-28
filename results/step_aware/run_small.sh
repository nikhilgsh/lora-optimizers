#!/bin/bash
# The three sides of width <= 2048 with the full cross-stream U-statistic for m2..m5 (outputs *.u.json / *.u.log).
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ffcv-pl
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a32f5515cb4f9014e
cd "$W" || exit 9
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for s in 3.v_proj.B 3.q_proj.A 3.q_proj.B; do
  timeout 1200 python scripts/diag/step_aware.py --side "$s" --out "results/step_aware/$s.u.json" > "results/step_aware/$s.u.log" 2>&1 &
done
wait
grep -c STEP_AWARE_SIDE_OK results/step_aware/3.*.u.log
