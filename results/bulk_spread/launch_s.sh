#!/bin/bash
# Symmetrized cross-fit Lanczos (MS_MODE=slanczos) on S = 1/2(PM_AP PM_BP + PM_BP PM_AP), start seed 4000 (paired across
# metrics), 30 steps with T_S dumps at 10 and 20. usage: launch_s.sh <metric> <gpu>
O=/mnt/home/nghosh/lora/results/bulk_spread
export MS_MODE=slanczos MS_SEED=1000 MS_BSEED=4000 MS_DITERS=30 MS_DUMP=10,20 MS_TIMEOUT=5800
bash $O/run_unit.sh s30_$1 $2 64 $1 1 > $O/drv_s30_$1.txt 2>&1
