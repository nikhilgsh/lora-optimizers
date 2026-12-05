#!/bin/bash
# Record kl-lowrank-polar-lora (Nystrom PoLoRA, k=256) from scratch with full
# checkpoints (adapter + optimizer state) at start-up steps, for
# scripts/diag/metric_vs_truth.py. Config = the source runs' recorded command lines:
#   B16  : logs/lowrank_linear_llama32_openmath_r256_k256 (lr 5.5e-2, accum 4, 9000 steps, linear)
#   B128 : logs/bsz_lowrank_lin0_k256_llama32_openmath_r256_b128_ext (lr 1e-1, accum 32, 1125 steps, linear)
# --max_steps stays the full run's so the linear lr schedule is identical; --halt_after_step stops early.
# usage: staleness_startup_record.sh <b16|b128> <ckpt_dir>
set -eo pipefail
which_b=$1; ckpt_dir=$2
case "$which_b" in
  b16)  accum=4;  max_steps=9000; eval_every=250; lr=5.5e-2 ;;
  b128) accum=32; max_steps=1125; eval_every=125; lr=1e-1 ;;
  *) echo "unknown batch tag $which_b" >&2; exit 2 ;;
esac
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/inductor_${USER:-u}_$$}"
python train_lora.py --model_name meta-llama/Llama-3.2-1B \
  --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32 --data_pipeline_version packed_v1.1 \
  --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 --compile \
  --batch_size 4 --grad_accum_steps "$accum" --max_steps "$max_steps" --eval_every "$eval_every" \
  --lr "$lr" --lr_scheduler_type linear --warmup_steps 0 --optimizer kl-lowrank-polar-lora --seed 0 \
  --lora_r 256 --lora_alpha 256 --beta1 0.9 --curvature_beta 0.99 --precond_refresh_every 10 \
  --precond_delta 1e-4 --polar_method polar_express --muon_ns_steps 8 --cw_picard_iters 1 --cw_nesterov \
  --cw_metric_init 1e-12 --precond_method gram_ns --higham_iters 8 --log_basic_diagnostics \
  --optim_diagnostics_every 100 --lowrank_rank 256 --lowrank_oversample 64 --lowrank_refresh_every 200 \
  --no-lowrank_live_spectrum --lowrank_stagger 1 --lowrank_innovation off --lowrank_state compact \
  --checkpoint_dir "$ckpt_dir" --checkpoint_keep_last 0 --checkpoint_every 100000 \
  --checkpoint_extra_steps "${CKPT_STEPS:-25,50,100,199,201,400}" --halt_after_step "${HALT:-400}" \
  --keep_checkpoints
