#!/bin/bash
# polon_d8 and I bulk units on GPUs 1, 2 (polon goes on GPU 0 after the smoke): same seeds as launch.sh.
O=/mnt/home/nghosh/lora/results/bulk_spread
MS_SEED=1000 MS_BSEED=3000 bash $O/run_unit.sh b64_polon_d8 1 64 polon_d8 16 > $O/drv_polon_d8.txt 2>&1 &
MS_SEED=1000 MS_BSEED=3000 bash $O/run_unit.sh b64_I 2 64 I 16 > $O/drv_I.txt 2>&1 &
wait
