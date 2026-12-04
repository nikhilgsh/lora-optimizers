#!/bin/bash
# Local smoke of polon with --lowrank_damping_ref mean --lowrank_damping C (results/polon_theta/DESIGN.md), through
# results/dense_h2h/profile_run.py. The argv is the dense_h2h smoke's (results/dense_h2h/smoke/smoke_cell.sh, as recorded
# in results/dense_h2h/smoke/polon.out): production flags of results/dense_h2h/run_cell.sh, polon arm, with the
# smoke overrides --batch_size 1 --grad_accum_steps 16 --max_steps 40 --lowrank_refresh_every 20 --lr 2e-1
# --lr_scheduler_type constant, eager optimizer step; plus the two new flags.
# Usage: smoke_cell.sh <tag> [C=0.0712]
set -eo pipefail
TAG=${1:?tag}; C=${2:-0.0712}
W=$(cd "$(dirname "$0")/../../.." && pwd)
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_polon_theta_smoke
OUT="$W/results/polon_theta/smoke"
PY=/mnt/home/nghosh/miniforge3/envs/ffcv-pl/bin/python
"$PY" -u "$W/results/dense_h2h/profile_run.py" "$OUT/$TAG.prof.json" -- \
  --model_name meta-llama/Llama-3.2-1B --data_dir /mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32 \
  --data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 --compile \
  --batch_size 1 --grad_accum_steps 16 --max_steps 40 --eval_every 40 --train_loss_every 1 --lr 2e-1 \
  --lr_scheduler_type constant --warmup_steps 0 --optimizer kl-lowrank-polar-lora --seed 0 --lora_r 256 --lora_alpha 256 \
  --beta1 0.9 --curvature_beta 0.99 --precond_refresh_every 10 --precond_delta 1e-4 --polar_method polar_express \
  --muon_ns_steps 8 --cw_picard_iters 1 --cw_nesterov --cw_metric_init 1e-12 --precond_method gram_ns --higham_iters 8 \
  --log_basic_diagnostics --optim_diagnostics_every 100 --lowrank_rank 256 --lowrank_oversample 64 \
  --lowrank_refresh_every 20 --no-lowrank_live_spectrum --lowrank_stagger 1 --lowrank_innovation off \
  --lowrank_state compact --no-cw_center_stats --cw_merged_fro --precond one-sided --cw_rside_switch_frac none \
  --lowrank_damping_ref mean --lowrank_damping "$C" > "$OUT/$TAG.out" 2> "$OUT/$TAG.err"
