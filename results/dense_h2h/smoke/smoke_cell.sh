#!/bin/bash
# Local smoke of one dense_h2h arm through profile_run.py (per-step / per-phase timing). The production command's
# flags (results/dense_h2h/run_cell.sh) except: --max_steps STEPS with a constant lr (= the production hold_power
# schedule's lr over steps <= 562), --grad_accum_steps ACCUM, --lowrank_refresh_every REFRESH (so a refresh, and the
# dense eigh, falls inside the smoke), no checkpointing.
# Usage: [STEPS=40] [ACCUM=8] [REFRESH=20] [STEP_COMPILE=1] smoke_cell.sh <tag> <polon|A|D> [extra train flags...]
set -eo pipefail
TAG=${1:?tag}; ARM=${2:?arm}; shift 2
W=/mnt/home/nghosh/lora/.claude/worktrees/agent-a2f91a60ea6b1ec45
STEPS=${STEPS:-40}; ACCUM=${ACCUM:-8}; REFRESH=${REFRESH:-20}; STEP_COMPILE=${STEP_COMPILE:-1}
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_dense_h2h_smoke
case "$ARM" in
  polon) arm=() ;;
  A) arm=(--lowrank_dense_ref --lowrank_dense_damping_ref mean --lowrank_dense_damping 0.45) ;;
  D) arm=(--lowrank_dense_ref --lowrank_dense_damping_ref mean --lowrank_dense_damping 0.45 --lowrank_dense_power 0.5) ;;
  *) echo "bad arm $ARM"; exit 2 ;;
esac
sc=(); [ "$STEP_COMPILE" = 1 ] && sc=(--step_compile --step_compile_mode reduce-overhead)
OUT="$W/results/dense_h2h/smoke"
PY=/mnt/home/nghosh/miniforge3/envs/ffcv-pl/bin/python
"$PY" -u "$W/results/dense_h2h/profile_run.py" "$OUT/$TAG.prof.json" -- \
  --model_name meta-llama/Llama-3.2-1B --data_dir /mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32 \
  --data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 --compile \
  --batch_size 4 --grad_accum_steps "$ACCUM" --max_steps "$STEPS" --eval_every "$STEPS" --train_loss_every 1 --lr 2e-1 \
  --lr_scheduler_type constant --warmup_steps 0 --optimizer kl-lowrank-polar-lora --seed 0 --lora_r 256 --lora_alpha 256 \
  --beta1 0.9 --curvature_beta 0.99 --precond_refresh_every 10 --precond_delta 1e-4 --polar_method polar_express \
  --muon_ns_steps 8 --cw_picard_iters 1 --cw_nesterov --cw_metric_init 1e-12 --precond_method gram_ns --higham_iters 8 \
  --log_basic_diagnostics --optim_diagnostics_every 100 --lowrank_rank 256 --lowrank_oversample 64 \
  --lowrank_refresh_every "$REFRESH" --no-lowrank_live_spectrum --lowrank_stagger 1 --lowrank_innovation off \
  --lowrank_state compact --no-cw_center_stats --cw_merged_fro --precond one-sided --cw_rside_switch_frac none \
  "${sc[@]}" "${arm[@]}" "$@" > "$OUT/$TAG.out" 2> "$OUT/$TAG.err"
