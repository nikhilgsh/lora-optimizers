#!/bin/bash
# Six moment units (mspec_wrap.py MS_MODE=moments, k = 64) on the six GPUs of one allocation: per metric two
# processes of 8 probes, seeds 2000-2007 and 2008-2015 (the same seeds for every metric: paired across metrics).
O=/mnt/home/nghosh/lora/results/m_spectrum
cd $O
g=0
for m in polon polon_d8 I; do
  for h in 0 1; do
    MS_MODE=moments MS_SEED=$((2000 + 8 * h)) timeout 6000 bash run_unit.sh mom64_${m}_h$h $g 64 $m 8 > drv_mom_${m}_h$h.txt 2>&1 &
    g=$((g + 1))
  done
done
wait
echo "moments all done $(date +%H:%M)"
