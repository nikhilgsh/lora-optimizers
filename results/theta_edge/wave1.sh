#!/bin/bash
O=/mnt/home/nghosh/lora/results/theta_edge
i=0
for v in polon fam ident d1e-8; do
  bash $O/run_unit.sh $v 4500 $i >> $O/driver.log 2>&1 &
  i=$((i + 1))
done
wait; echo WAVE1_DONE >> $O/driver.log
