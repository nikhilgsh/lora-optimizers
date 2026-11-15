#!/bin/bash
# A-/B-branch GN curvature at the ab_split probe checkpoint (results/ab_split/curvature_predictions.json).
# Stage 1: mini chain check (K=2 draws, 2 contexts, no per-pair noise) -> must print a branch_curvature event.
# Stage 2: K=8 draws, 16 contexts, per-pair noise for 1 draw.
set -eo pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate /mnt/ceph/users/nghosh/envs/ffcv-pl-rocm
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
D=results/ab_split
CK=/mnt/ceph/users/nghosh/lora_ckpt/ab_split/probe/ckpt/ckpt_step1000
python -u scripts/diag/update_noise_run.py $D/probe_train.out $CK $D/curv_mini.json --bcurv 2 2 0 > $D/curv_mini.out 2> $D/curv_mini.err
grep -q '"event": "branch_curvature"' $D/curv_mini.out || { echo "MINI_FAIL"; exit 1; }
echo MINI_OK
python -u scripts/diag/update_noise_run.py $D/probe_train.out $CK $D/curvature.json --bcurv 8 16 1 > $D/curv.out 2> $D/curv.err
grep '"event": "branch_curvature"' $D/curv.out && echo CURV_DONE
