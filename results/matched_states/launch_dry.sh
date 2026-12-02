#!/bin/bash
# dry checks (setup + one timed product) of the cand-state metric code paths, GPUs 2-3 (the polon paths run for real)
D=/mnt/home/nghosh/lora/results/matched_states
export MS_DRY=1
timeout 900 bash $D/run_slq.sh 2 cand 4500 own 1000 > $D/logs/dry2.txt 2>&1 &
timeout 900 bash $D/run_slq.sh 3 cand 4500 polonrule 1000 > $D/logs/dry3.txt 2>&1 &
wait
