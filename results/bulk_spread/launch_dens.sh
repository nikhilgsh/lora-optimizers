#!/bin/bash
# Deflated-Lanczos bulk density (MS_MODE=dlanczos, 40 steps on P M_A P, M_B compression), 2 paired probes per metric
# (start seeds 4000, 4001); Q = 20-step A-Krylov basis from seed 1000. GPU 0: smoke (3+3 steps) then I; GPU 1 polon; GPU 2 polon_d8.
O=/mnt/home/nghosh/lora/results/bulk_spread
export MS_MODE=dlanczos MS_SEED=1000 MS_BSEED=4000 MS_DITERS=40 MS_TIMEOUT=10000
bash $O/run_unit.sh d40_polon 1 64 polon 2 > $O/drv_d40_polon.txt 2>&1 &
bash $O/run_unit.sh d40_polon_d8 2 64 polon_d8 2 > $O/drv_d40_polon_d8.txt 2>&1 &
( MS_ITERS=3 MS_DITERS=3 MS_TIMEOUT=1500 bash $O/run_unit.sh dsmoke 0 64 polon 1 > $O/drv_dsmoke.txt 2>&1
  grep -q MS_DONE $O/logs/dsmoke.out || { echo "DSMOKE FAILED"; exit 1; }
  bash $O/run_unit.sh d40_I 0 64 I 2 > $O/drv_d40_I.txt 2>&1 ) &
wait
