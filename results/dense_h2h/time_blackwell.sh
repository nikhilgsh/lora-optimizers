#!/bin/bash
# Production-card timing for dense_h2h (run on the rtxblackwell allocation, one GPU, runs strictly sequential/solo).
# Production shape: bs 4 x accum 32 (B128), Llama-3.2-1B r256, the production flags (smoke/smoke_cell.sh), 12 steps,
# --lowrank_refresh_every 10 so one refresh (polon refit + dense eigh) falls at step 10. Arms: polon eager step (as
# the paired trunks ran), polon compiled step (reduce-overhead, for the eager-vs-compiled delta), dense A, dense D.
# Usage: time_blackwell.sh <suffix> [arms...]
cd /mnt/home/nghosh/lora/.claude/worktrees/agent-a2f91a60ea6b1ec45
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
SUF=${1:?suffix}; shift
ARMS=${*:-polon polonc A D}
S=results/dense_h2h/smoke
for a in $ARMS; do
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader > "$S/bw_${a}_${SUF}.gpu_before"
  case "$a" in
    polonc) STEPS=12 ACCUM=32 REFRESH=10 STEP_COMPILE=1 bash $S/smoke_cell.sh "bw_${a}_${SUF}" polon ;;
    *)      STEPS=12 ACCUM=32 REFRESH=10 STEP_COMPILE=0 bash $S/smoke_cell.sh "bw_${a}_${SUF}" "$a" ;;
  esac
  echo "bw_${a}_${SUF} rc=$?" >> "$S/bw_${SUF}.status"
done
echo DONE >> "$S/bw_${SUF}.status"
