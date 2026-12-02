#!/bin/bash
# GPU 0: smoke (3 Lanczos steps, 1 probe) of the bulk path, then the production polon unit.
O=/mnt/home/nghosh/lora/results/bulk_spread
MS_ITERS=3 MS_SEED=1000 MS_BSEED=3000 bash $O/run_unit.sh smoke 0 64 polon 1 > $O/drv_smoke.txt 2>&1
grep -q MS_DONE $O/logs/smoke.out || { echo "SMOKE FAILED"; exit 1; }
MS_SEED=1000 MS_BSEED=3000 bash $O/run_unit.sh b64_polon 0 64 polon 16 > $O/drv_polon.txt 2>&1
