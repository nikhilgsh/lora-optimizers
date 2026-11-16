#!/bin/bash
# Smoke of the kfac part (1 draw, 2 contexts, 2 passes) on the local CUDA card; output under results/ab_split/smoke/.
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
O=results/ab_split/smoke
LORA_CHECKPOINT_IDENTITY=local-checkpoint:/mnt/ceph/users/nghosh/lora_ckpt/ab_split/probe/ckpt timeout 900 python -u train_lora.py --model_name meta-llama/Llama-3.2-1B --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32 --data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 --batch_size 4 --grad_accum_steps 4 --lr 3e-3 --optimizer dimuon-split-lora --seed 0 --lora_r 256 --lora_alpha 256 --lr_scheduler_type constant --max_steps 1000 --eval_every 250 --cw_step_schedule results/ab_split/schedules/const_0.054.json --dms_split per_factor --no-log_basic_diagnostics --merged_step_every 0 --resume_from /mnt/ceph/users/nghosh/lora_ckpt/ab_split/probe/ckpt/ckpt_step1000 --branch_curv_draws 1 --branch_curv_ctx 2 --branch_curv_est_seq 2 --branch_curv_est_micro 0 --branch_curv_est_check 0 --branch_curv_est_parts kfac --branch_curv_est_out $O/curv_est_kfac_smoke.json > $O/curv_est_kfac_smoke.out 2> $O/curv_est_kfac_smoke.err
echo "curv_est kfac smoke exit $?"
