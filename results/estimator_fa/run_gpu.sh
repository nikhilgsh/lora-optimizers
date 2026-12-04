#!/bin/bash
# U1 runner on an allocation node: smoke (1 pair, 2 batches per half), then the full capture.
# usage: run_gpu.sh <ckpt_step dir> <tag>
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a92a7d97dfee22da5
cd $W
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ffcv-pl
export PYTHONPATH=$W PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache
D=results/estimator_fa/logs; mkdir -p $D
TD=/mnt/ceph/users/nghosh/estimator_fa_T
(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname) > $D/gpu_node_$2.txt
timeout 900 python -u results/estimator_fa/gpu_capture.py $1 $TD/smoke_$2 --max_pairs 1 --n 2 > $D/gpu_smoke_$2.log 2>&1
grep -q GPU_CAPTURE_OK $D/gpu_smoke_$2.log
timeout 3600 python -u results/estimator_fa/gpu_capture.py $1 $TD --n 64 > $D/gpu_capture_$2.log 2>&1
grep GPU_CAPTURE_OK $D/gpu_capture_$2.log
