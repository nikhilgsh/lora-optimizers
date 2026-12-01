#!/bin/bash
# k = 64 cross-fit SLQ (mspec_wrap.py lanczos mode; seed 1000 at 40 steps for the 20-vs-40 check, others 20) on the six GPUs of the mspec2 allocation, one probe per
# GPU; the same seeds and context sets as polon (polon 1000/1001 on the mspec allocation, 1002 after k32).
O=/mnt/home/nghosh/lora/results/m_spectrum
cd $O
g=0
for spec in polon_d8:1000:40 polon_d8:1001:20 polon_d8:1002:20 I:1000:40 I:1001:20 I:1002:20; do
  IFS=: read m s it <<< "$spec"
  MS_SEED=$s MS_ITERS=$it timeout 6000 bash run_unit.sh k64_${m}_s$s $g 64 $m 1 > drv_k64_${m}_s$s.txt 2>&1 &
  g=$((g + 1))
done
wait
echo "lanczos64 all done $(date +%H:%M)"
