#!/bin/bash
# bash run_dir.sh: head_xf.py --per_dir for attn then mlp on the allocation's one GPU, foreground (alloc WORKER).
# Same checkpoint, code tree and arguments as run.sh's attn/mlp runs, plus per-direction cross-fit s2_j, n_j, τ_j.
# SPLIT: see head_xf.py
set -eo pipefail
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3
D=/mnt/home/nghosh/lora/results/head_xf
cd "$W"
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ffcv-pl
export PYTHONPATH=$W PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache
CK=/mnt/ceph/users/nghosh/lora_ckpt/polon_seed1/polon/ckpt_step4500   # same state as matched_states/fx_s4500_polon.pt and theta_ladder_xf m3
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader > $D/dir_node_gpu.txt
for mods in attn mlp; do
    timeout 9000 python -u $D/head_xf.py "$CK" $D/dir_$mods --modules $mods --per_dir > $D/dir_$mods.log 2>&1
done
grep -c HEAD_XF_OK $D/dir_attn.log $D/dir_mlp.log
