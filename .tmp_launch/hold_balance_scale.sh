#!/bin/bash
# init-scale sweep of the matrix-balanced shifted init (T2c<c>) and PiSSA-style init (PIc<c>) vs T0, x {linear
# 0.85/1/1.15, no-hold 1.3/1.5/1.75}; per B on its own GPU: sanity (T60, scale layout) -> main batch; rank check on GPU 0
set -o pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONPATH=scripts/toy:. OMP_NUM_THREADS=4
L=results/lora_teacher_ce/hold_balance/logs; mkdir -p $L
S=scripts/toy/lora_teacher_ce_hold_balance.py
python scripts/toy/ce_rng_device_check.py > $L/fingerprint_scale.txt 2>&1
one() {
  local g=$1 B=$2
  export CUDA_VISIBLE_DEVICES=$g
  python $S sanity $B 60 scale > $L/sanity_scale_B$B.log 2>&1 || { echo "B$B SCALE SANITY FAIL" >> $L/status.txt; return; }
  python $S run $B scale > $L/run_scale_B$B.log 2>&1 && echo "B$B SCALE RUN DONE" >> $L/status.txt || echo "B$B SCALE RUN FAIL" >> $L/status.txt
}
CUDA_VISIBLE_DEVICES=0 python $S rankcheck > $L/rankcheck.log 2>&1 || echo "RANKCHECK FAIL" >> $L/status.txt
one 0 128 &
one 1 16 &
wait
echo SCALE_DONE >> $L/status.txt
