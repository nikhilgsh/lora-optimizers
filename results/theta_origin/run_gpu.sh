#!/bin/bash
# alloc WORKER: gpu_pass.py on 28 sides (layers 5, 11) of polon_seed1 s4500; smoke (1 pair, 4 batches) first.
# SPLIT: see gpu_pass.py
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a29a73b196c7adcd6
cd $W
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ffcv-pl
export PYTHONPATH=$W PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache
D=results/theta_origin
TD=/mnt/ceph/users/nghosh/theta_origin_T
mkdir -p $TD
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > $D/gpu_node.txt; hostname >> $D/gpu_node.txt
timeout 900 python -u $D/gpu_pass.py $TD/smoke.pt --max_pairs 1 --n 2 > $D/gpu_smoke.log 2>&1
grep -q GPU_PASS_OK $D/gpu_smoke.log
timeout 3600 python -u $D/gpu_pass.py $D/gpu_pass.pt --layers 5,11 --n 48 --tdir $TD > $D/gpu_pass.log 2>&1
grep -c GPU_PASS_OK $D/gpu_pass.log
