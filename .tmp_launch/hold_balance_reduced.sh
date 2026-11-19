#!/bin/bash
# reduced balance sweep: treatments T0/T1/T1s/T2/T2s (+T1p/T1sp at B16) x {linear 0.85/1/1.15, no-hold 1.3/1.5/1.75};
# per B on its own GPU: sanity (T60, reduced layout) -> main batch
set -o pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONPATH=scripts/toy:. OMP_NUM_THREADS=4
L=results/lora_teacher_ce/hold_balance/logs; mkdir -p $L
S=scripts/toy/lora_teacher_ce_hold_balance.py
python scripts/toy/ce_rng_device_check.py > $L/fingerprint_reduced.txt 2>&1
one() {
  local g=$1 B=$2
  export CUDA_VISIBLE_DEVICES=$g
  python $S sanity $B 60 reduced > $L/sanity_reduced_B$B.log 2>&1 || { echo "B$B REDUCED SANITY FAIL" >> $L/status.txt; return; }
  python $S run $B reduced > $L/run_reduced_B$B.log 2>&1 && echo "B$B REDUCED RUN DONE" >> $L/status.txt || echo "B$B REDUCED RUN FAIL" >> $L/status.txt
}
one 0 128 &
one 1 16 &
wait
echo REDUCED_DONE >> $L/status.txt
