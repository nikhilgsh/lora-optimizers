#!/bin/bash
# bash run.sh <gpu> <modules> <out_name> [extra args]: one tail_xf process on one GPU of the allocation (nohup, logs here)
# SPLIT: see tail_xf.py
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3
D=/mnt/home/nghosh/lora/results/tail_signal
cd "$W"
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ffcv-pl
export PYTHONPATH=$W PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache
CK=/mnt/ceph/users/nghosh/lora_ckpt/ema_polon_lin0_k256_llama32_openmath_r256_b16/task_2/ckpt_step4500
g=$1; mods=$2; out=$3; shift 3
CUDA_VISIBLE_DEVICES=$g nohup timeout 9000 python -u $D/tail_xf.py "$CK" $D/$out --modules $mods "$@" > $D/$out.log 2>&1 &
echo "launched $out on GPU $g pid $!"
