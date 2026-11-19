#!/bin/bash
# T0-only follow-up: extend the no-hold / hold-T/8 peak grid upward to bracket them (premise of the hold-balance study failed)
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export PYTHONPATH=scripts/toy:. OMP_NUM_THREADS=4
L=results/lora_teacher_ce/hold_balance/logs
S=scripts/toy/lora_teacher_ce_hold_balance.py
CUDA_VISIBLE_DEVICES=0 python $S premise 128 ext > $L/premiseext_B128.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python $S premise 16 ext > $L/premiseext_B16.log 2>&1 &
wait
echo EXT_DONE >> $L/status.txt
