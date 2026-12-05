#!/bin/bash
# driver.sh: the four _h units (cand, l1) x (500, 2000) on GPUs 0-3 of one allocation, in parallel.
O=/mnt/home/nghosh/lora/results/gap_model/eos_h
i=0
for st in 2000 500; do
  for arm in lin_cand_lr0.12 lin_cand_l1_lr0.12; do
    bash $O/run_unit.sh $arm $st $i >> $O/driver.log 2>&1 &
    i=$((i + 1))
  done
done
wait; echo DRIVER_DONE >> $O/driver.log
