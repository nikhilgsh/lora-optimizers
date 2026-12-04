#!/bin/bash
# Per-batch side rows for the post-msign gate (gpu_rows.py), step 562, 128 B16 batches, loader seed 21.
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a92a7d97dfee22da5
cd $W
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ffcv-pl
export PYTHONPATH=$W PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache
timeout 2400 python -u results/estimator_fa/gpu_rows.py \
  /mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1/ckpt_step562 \
  /mnt/ceph/users/nghosh/estimator_fa_T/rows562_seed21 --nb 128 --seed 21 > results/estimator_fa/logs/gpu_rows_s562.log 2>&1
grep GPU_ROWS_OK results/estimator_fa/logs/gpu_rows_s562.log
