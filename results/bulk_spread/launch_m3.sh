#!/bin/bash
# Cross-fit deflated third moment (MS_MODE=m3) on GN sets B, C, D, probes seeds 5000-5007 shared by both arms;
# polon then polon_d8 on one GPU. usage: launch_m3.sh <gpu>
O=/mnt/home/nghosh/lora/results/bulk_spread
export MS_MODE=m3 MS_SEED=1000 MS_BSEED=5000 MS_TIMEOUT=2700
for m in polon polon_d8; do bash $O/run_unit.sh m3_$m $1 64 $m 8 > $O/drv_m3_$m.txt 2>&1; done
