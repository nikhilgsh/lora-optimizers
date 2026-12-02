#!/bin/bash
# Three bulk-spread units (one per d-side metric) on the three GPUs of one allocation; Lanczos start seed 1000
# (reproduces results/m_spectrum k64 seed-1000 basis), Hutchinson probes seeds 3000-3015 shared by all metrics (paired).
O=/mnt/home/nghosh/lora/results/bulk_spread
g=0
for m in polon polon_d8 I; do
  MS_SEED=1000 MS_BSEED=3000 bash $O/run_unit.sh b64_$m $g 64 $m 16 > $O/drv_$m.txt 2>&1 &
  g=$((g + 1))
done
wait
echo "bulk all done $(date +%H:%M)"
