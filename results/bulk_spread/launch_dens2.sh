#!/bin/bash
# second paired probe (start seed 4001) with dumps at 20, 30: run_unit.sh <tag> <gpu> 64 <metric> 1. usage: launch_dens2.sh <metric> <gpu>
O=/mnt/home/nghosh/lora/results/bulk_spread
export MS_MODE=dlanczos MS_SEED=1000 MS_BSEED=4001 MS_DITERS=40 MS_DUMP=20,30 MS_TIMEOUT=6600
bash $O/run_unit.sh d40s1_$1 $2 64 $1 1 > $O/drv_d40s1_$1.txt 2>&1
