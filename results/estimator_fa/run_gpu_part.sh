#!/bin/bash
# One part of a split U1 capture. usage: run_gpu_part.sh <ckpt_step dir> <offset> <n> <tag>
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a92a7d97dfee22da5
cd $W
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ffcv-pl
export PYTHONPATH=$W PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache
D=results/estimator_fa/logs; mkdir -p $D
TD=/mnt/ceph/users/nghosh/estimator_fa_T
S=$(basename $1)
timeout 3600 python -u results/estimator_fa/gpu_capture.py $1 $TD --n $3 --offset $2 --tag $4 --seed $5 > $D/gpu_capture_${S}$4.log 2>&1
grep GPU_CAPTURE_OK $D/gpu_capture_${S}$4.log
