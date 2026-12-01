#!/bin/bash
# both arms in parallel on GPUs 0 and 1 of one allocation (napkin, then the full per-document B pass)
O=/mnt/home/nghosh/lora/results/repair_noise
bash $O/run_b.sh lin_cand_lr0.12 0 > $O/logs/b_driver_cand.log 2>&1 &
bash $O/run_b.sh lin_cand_l1_lr0.12 1 > $O/logs/b_driver_l1.log 2>&1 &
wait
