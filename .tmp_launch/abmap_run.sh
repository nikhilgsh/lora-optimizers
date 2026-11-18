#!/bin/bash
# CE toy a x beta map orchestrator on one 2-GPU allocation (16 one-thread processes per GPU); args passed through
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora
export PYTHONPATH=/mnt/ceph/users/nghosh/loratoy_src_ce OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
python scripts/toy/lora_teacher_ce_abmap.py --gpus 0,1 --slots 16 "$@"
