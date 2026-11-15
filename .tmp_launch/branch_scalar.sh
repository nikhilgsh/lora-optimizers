#!/bin/bash
# Per-branch scalar sign model at the ab_split probe ckpt_step1000 (lora_playground/branch_curvature.py branch_scalar).
# LORA_CHECKPOINT_IDENTITY: the probe run checkpoint declares the parent ckpt dir; without it train.py rejects the resume as a lineage fork.
# Usage: branch_scalar.sh <tag> <env> [extra train.py args...]. Same command as curv_est.sh (pilot = 8 draws, 16 ctx: the
# mean step and contexts of curvature.json) plus --branch_scalar_out.
TAG=$1; ENV=$2; shift 2
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate $ENV
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
O=results/ab_split
LORA_CHECKPOINT_IDENTITY=local-checkpoint:/mnt/ceph/users/nghosh/lora_ckpt/ab_split/probe/ckpt timeout 4800 python -u train_lora.py --model_name meta-llama/Llama-3.2-1B --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32 --data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 --batch_size 4 --grad_accum_steps 4 --lr 3e-3 --optimizer dimuon-split-lora --seed 0 --lora_r 256 --lora_alpha 256 --lr_scheduler_type constant --max_steps 1000 --eval_every 250 --cw_step_schedule results/ab_split/schedules/const_0.054.json --dms_split per_factor --no-log_basic_diagnostics --merged_step_every 0 --resume_from /mnt/ceph/users/nghosh/lora_ckpt/ab_split/probe/ckpt/ckpt_step1000 --branch_curv_draws 8 --branch_curv_ctx 16 --branch_scalar_out $O/branch_scalar$TAG.json "$@" > $O/branch_scalar$TAG.out 2> $O/branch_scalar$TAG.err
echo "branch_scalar$TAG exit $?"
