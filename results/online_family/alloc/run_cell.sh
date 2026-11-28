#!/bin/bash
# usage: run_cell.sh <side> [extra args]; one online_family.py replay (all variants + diagnostics) for one side
cd /mnt/home/nghosh/lora/.claude/worktrees/agent-a49e0314aa1cf560d
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ffcv-pl
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
R=results/online_family
side="$1"; shift
timeout 3000 python -u scripts/diag/online_family.py --side "$side" --out "$R/$side.json" "$@" > "$R/$side.log" 2>&1
echo "EXIT rc=$?" >> "$R/$side.log"
