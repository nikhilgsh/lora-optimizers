#!/bin/bash
# cross-fit z of the step-2000 Ritz vectors (GN on held-out contexts 32..63), both arms on GPUs 0 and 1
O=/mnt/home/nghosh/lora/results/repair_noise
RN_MODE=zcross RN_ZB=32,64 RN_SUFFIX=_zx bash $O/run_b.sh lin_cand_lr0.12 0 > $O/logs/zx_driver_cand.log 2>&1 &
RN_MODE=zcross RN_ZB=32,64 RN_SUFFIX=_zx bash $O/run_b.sh lin_cand_l1_lr0.12 1 > $O/logs/zx_driver_l1.log 2>&1 &
wait
