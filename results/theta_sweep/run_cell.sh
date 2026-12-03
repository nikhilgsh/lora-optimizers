#!/bin/bash
# One cell of the damped-d-side θ sweep: polon (results/polon_seed1/ref.out's exact command, seed 0, lr 0.12,
# Nesterov, linear 9000 steps, B16, r256, Llama-3.2-1B OpenMath packed_v1.1) plus
#   --damped_placement <raw|whitened> --damped_theta_rule fixed --damped_theta_value <θ̃>.
# θ̃ is in polon's normalized units (optim.damping_theta, rule "fixed": θ̃ = value; polon's own floor is θ̃ = δ =
# --precond_delta 1e-4), and the damping is ADDED on top of polon's δ (raw: Y = (T̂ + θ̃ I)^-1 with T̂ already
# floored at δ; whitened: the equal-trace θ' = θ̃ d / tr D_r). θ̃ = 3e-4 / 3e-3 is 3x / 30x polon's floor.
# Checkpoints: rolling last 2 + steps 2000/4500/7000/8500 retained after a clean finish (as polon_seed1).
# Resume and multiqueue migration: --resume_from the same per-cell CHECKPOINT_DIR (the trainer yields on MQ_YIELD_FILE).
# Usage: [LR=<lr>] run_cell.sh <placement> <theta_tilde> <tag>
# Smoke-only overrides (unset in production): MAX_STEPS EVAL_EVERY CKPT_EVERY KEEP_FRACS KEEP_STEPS CHECKPOINT_DIR
#   OUT REFRESH_EVERY
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
PLACEMENT=${1:?placement}; THETA=${2:?theta}; TAG=${3:?tag}
case "$PLACEMENT" in raw|whitened) ;; *) echo "bad placement $PLACEMENT"; exit 2;; esac
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
MAX_STEPS=${MAX_STEPS:-9000}
LR=${LR:-1.2e-1}   # production cells: 0.12 (control lr); lr-dependence test: 0.07, 0.19 (polon ladder rungs)
EVAL_EVERY=${EVAL_EVERY:-250}
CKPT_EVERY=${CKPT_EVERY:-500}
# round(f*9000) = 2000, 4500, 7000, 8500
KEEP_FRACS=${KEEP_FRACS:-0.222222,0.5,0.777778,0.944444}
KEEP_STEPS=${KEEP_STEPS:-2000 4500 7000 8500}
REFRESH_EVERY=${REFRESH_EVERY:-200}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-/mnt/ceph/users/nghosh/lora_ckpt/theta_sweep/$TAG}
OUT=${OUT:-/mnt/home/nghosh/lora/results/theta_sweep}
mkdir -p "$OUT" "$CHECKPOINT_DIR"
cd /mnt/home/nghosh/lora
export LORA_CHECKPOINT_IDENTITY="theta_sweep/$TAG"
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_theta_sweep_${TAG}
DATA=/mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32
argv=(
    --model_name meta-llama/Llama-3.2-1B --data_dir "$DATA" --data_pipeline_version packed_v1.1
    --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 --compile
    --batch_size 4 --grad_accum_steps 4 --max_steps "$MAX_STEPS" --eval_every "$EVAL_EVERY" --seed 0
    --lora_r 256 --lora_alpha 256 --optimizer kl-lowrank-polar-lora
    --log_basic_diagnostics --optim_diagnostics_every 100
    --lr "$LR" --lr_scheduler_type linear --warmup_steps 0
    --beta1 0.9 --curvature_beta 0.99 --precond_refresh_every 10 --precond_delta 1e-4
    --polar_method polar_express --muon_ns_steps 8 --cw_picard_iters 1 --cw_nesterov --cw_metric_init 1e-12
    --precond_method gram_ns --higham_iters 8
    --lowrank_rank 256 --lowrank_oversample 64 --lowrank_refresh_every "$REFRESH_EVERY" --no-lowrank_live_spectrum
    --lowrank_stagger 1 --lowrank_innovation off --lowrank_state compact --no-lowrank_refresh_warmup
    --no-cw_center_stats --cw_merged_fro --precond one-sided
    --cw_rside_switch_frac none --cw_rside_estimator none --cw_rside_direction none
    --cw_rside_switch_kind both --cw_rside_ramp_steps 0
    --damped_placement "$PLACEMENT" --damped_theta_rule fixed --damped_theta_value "$THETA"
    --checkpoint_dir "$CHECKPOINT_DIR" --resume_from "$CHECKPOINT_DIR"
    --checkpoint_keep_last 2 --checkpoint_every "$CKPT_EVERY"
    --checkpoint_keep_fracs "$KEEP_FRACS"
)
echo "THETA_SWEEP_START $TAG host=$(hostname) job=${SLURM_JOB_ID:-local} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) resume=${MQ_RESUME:-0}"
rc=0
python -u train_lora.py "${argv[@]}" >> "$OUT/$TAG.out" 2>> "$OUT/$TAG.err" || rc=$?
if [ "$rc" = 76 ]; then echo "THETA_SWEEP_YIELD $TAG (multiqueue handoff)"; exit 76; fi
n=$(grep -c '"event": "eval"' "$OUT/$TAG.out" || true)
nexp=$(( MAX_STEPS / EVAL_EVERY ))
miss=""
for s in $KEEP_STEPS; do [ -d "$CHECKPOINT_DIR/ckpt_step$s" ] || miss="$miss $s"; done
act=$(grep -c "damping active from step" "$OUT/$TAG.out" || true)
echo "THETA_SWEEP_EXIT $TAG rc=$rc evals=$n (expect >= $nexp) damping_active_lines=$act missing_ckpts=[${miss# }] kept=$(ls "$CHECKPOINT_DIR" | tr '\n' ' ')"
[ "$rc" = 0 ] && [ "$n" -ge "$nexp" ] && [ -z "$miss" ] && [ "$act" -ge 1 ]
