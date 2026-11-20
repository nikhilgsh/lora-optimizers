#!/bin/bash
# Debug the failed G bit-for-bit repro: current code x2 (determinism), current code with probes, G-commit code (bbe02fab).
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
L=results/lora_teacher_ce/snr_schedule/logs; mkdir -p $L
D=/mnt/ceph/users/nghosh/snr_dbg_src_bbe02fab
( export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=scripts/toy:.; python .tmp_launch/snr_dbg_grepro.py current 2 > $L/dbg_current.log 2>&1 ) &
( export CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$D/scripts/toy:$D; python .tmp_launch/snr_dbg_grepro.py gcommit 1 > $L/dbg_gcommit.log 2>&1 ) &
( export CUDA_VISIBLE_DEVICES=2 PYTHONPATH=scripts/toy:.; python .tmp_launch/snr_dbg_grepro.py current_probe 1 probe > $L/dbg_probe.log 2>&1 ) &
wait
