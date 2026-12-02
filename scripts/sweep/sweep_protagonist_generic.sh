#!/bin/bash
# GENERIC protagonist wrapper (Polar-LoRA): KL-diag + full polar (PolarExpress PE=8)
# + Nesterov momentum (β1), k=1. Parameterized by model / data_dir / lora_r as trailing
# positionals (encoded per-cell in the params JSON) so the cell is captured in the task
# line — env vars do NOT propagate through submit.sh --emit-pending.
#
# Positional args (must match params JSON key order):
#   1: lr  2: optimizer  3: seed  4: precond_delta  5: beta1  6: model  7: data_dir  8: lora_r
#   9: precond_method (OPTIONAL — empty=gram_ns (protagonist default); "eigh"/"higham" override)
#  10: cw_metric_init (OPTIONAL — default "1e-12" = εI branch-free init; "zero"/"ones"/"delta" are ablations)
#  11: cw_solved_rho (OPTIONAL — "1" adds --cw_solved_rho, the solved magnitude rule; default off)
lr=${1:-3e-2}
optimizer=${2:-kl-diag-polar-lora}      # paper protagonist (was diag-shampoo-polar-lora; pivot 2026-06-11)
seed=${3:-0}
precond_delta=${4:-1e-4}
beta1=${5:-0.9}                          # locked protagonist β₁ (was 0.95)
model=${6:-allenai/OLMo-2-0425-1B}
data_dir=${7:-data/opc_sft_stage2_all_packed_seq2048}
lora_r=${8:-256}
precond_method=${9:-gram_ns}            # protagonist inverse-sqrt: Polar-Express Gram NS (was eigh)
cw_metric_init=${10:-1e-12}             # diagonal-metric (Q/P) init: εI=1e-12 (default, branch-free, ≡zero); zero/ones/delta are ablations
cw_solved_rho=${11:-0}                  # "1" = solved magnitude rule (ρ·t+ρ²=η, GPT-opt solved_rho port)
cw_rebalance_every=${12:-0}             # K>0: re-factor each pair to B'ᵀB'=A'A'ᵀ (same BA) every K steps; 0 = off
cw_step_schedule=${13:-none}            # path to a realized merged-step schedule JSON; "none" = off
lr_scheduler=${14:-constant}            # HF scheduler name (project default constant; "cosine" for the schedule-transfer test)
loss_delta_probe_batches=${15:-0}     # >0: log per-example held-out loss change of one step (event loss_delta) every merged_step_every steps
merged_step_spectrum=${16:-0}     # 1: also log event merged_spectrum (exact singular values of each pair's merged step)
grad_accum=${17:-4}     # gradient-accumulation microbatches per step (tokens/step = 4 x 2048 x grad_accum); batch-size sweep
[ -z "${17:-}" ] && [ -n "${GRAD_ACCUM:-}" ] && grad_accum=$GRAD_ACCUM     # legacy env override when the positional is absent
spectrum_args=(--no-merged_step_spectrum); [ "$merged_step_spectrum" = "1" ] && spectrum_args=(--merged_step_spectrum)
probe_fp32=${18:-0}     # 1: run the loss_delta probe forwards in float32, TF32 off (bf16 probe is rounding-noise dominated)
probe_fp32_args=(--no-loss_delta_probe_fp32); [ "$probe_fp32" = "1" ] && probe_fp32_args=(--loss_delta_probe_fp32)
warmup_steps=${19:-0}               # linear lr warmup steps before the schedule (project default 0)

sched_args=()
[ "$cw_step_schedule" != "none" ] && sched_args=(--cw_step_schedule "$cw_step_schedule")

solved_args=()
[ "$cw_solved_rho" = "1" ] && solved_args=(--cw_solved_rho)

# Inverse-sqrt method. Default gram_ns (protagonist). Pass an explicit "eigh"/"higham" at
# positional 9 to override; pass the empty string to fall through to train.py default None
# -> curvature-whiten family default eigh (the legacy 8-positional behavior).
precond_args=()
[ -n "$precond_method" ] && precond_args=(--precond_method "$precond_method" --higham_iters "${HIGHAM_ITERS:-8}")

# Per-task torch.compile cache dir: disBatch co-locates tasks on a node; a SHARED
# inductor/AOTAutograd cache gets corrupted by concurrent compiles (JSONDecodeError
# in AOTAutogradCache.load at startup). $$ (task PID) isolates each task's cache.
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/inductor_${USER:-u}_$$}"

compile_args=()
[ "${COMPILE:-1}" = "1" ] && compile_args=(--compile)

init_args=()
[ "${RANDOM_INIT_BASE:-0}" = "1" ] && init_args=(--random_init_base)     # base weights re-initialized (no pretraining)
mstep_args=()
[ -n "${MERGED_STEP_EVERY:-}" ] && mstep_args=(--merged_step_every "$MERGED_STEP_EVERY")
[ -n "${TARGET_MODULES:-}" ] && mstep_args+=(--target_modules "$TARGET_MODULES")   # e.g. q_proj,k_proj,v_proj,o_proj

[ "${NO_TF32:-0}" = "1" ] && mstep_args+=(--no_tf32)   # TF32 off: needed where r > a layer's width under --compile (singular r x r Gram)
[ "${FREEZE_LORA_A:-0}" = "1" ] && mstep_args+=(--freeze_lora_A)   # diagnostic: only B trains (A restored after each step)
[ "${RESUME_OVERRIDE_LR:-0}" = "1" ] && mstep_args+=(--resume_override_lr)
# WEIGHT_EMA_BETAS="0.99": keep a weight average and log event ema_eval at every eval; SAVE_EMA_ADAPTER=<path.safetensors>
# writes it at the end (one file per beta, "_b<beta>" inserted before the extension). Both off when unset.
[ -n "${WEIGHT_EMA_BETAS:-}" ] && mstep_args+=(--weight_ema_betas "$WEIGHT_EMA_BETAS")
[ -n "${SAVE_EMA_ADAPTER:-}" ] && mstep_args+=(--save_ema_adapter "$SAVE_EMA_ADAPTER")   # resume a checkpoint at this task's --lr (drain / swap tests)
# SAVE_FINAL_ADAPTER=1: write final LoRA factors next to the (cleaned-up) checkpoint dir, which is per-task unique
[ "${SAVE_FINAL_ADAPTER:-0}" = "1" ] && [ -n "${CHECKPOINT_DIR:-}" ] && mstep_args+=(--save_final_adapter "${CHECKPOINT_DIR%/}_final_adapter.safetensors")

diag_args=(--log_basic_diagnostics)
[ "${LOG_DIAGNOSTICS:-1}" = "0" ] && diag_args=(--no-log_basic_diagnostics)

ckpt_args=()
if [ -n "${CHECKPOINT_DIR:-}" ]; then
    ckpt_args=(
        --checkpoint_dir "$CHECKPOINT_DIR"
        --resume_from "$CHECKPOINT_DIR"
        --checkpoint_keep_last "${CHECKPOINT_KEEP_LAST:-2}"
    )
    [ -n "${CHECKPOINT_EVERY:-}" ] && ckpt_args+=(--checkpoint_every "$CHECKPOINT_EVERY")
    [ "${KEEP_CHECKPOINTS:-0}" = "1" ] && ckpt_args+=(--keep_checkpoints)   # retain after a clean finish (a later probe loads them)
fi

python train_lora.py \
    --model_name "$model" \
    --data_dir "$data_dir" \
    --data_pipeline_version "${DATA_PIPELINE_VERSION:-packed_v1.1}" \
    --max_seq_length 2048 \
    --attn_implementation sdpa \
    --device cuda \
    --bf16 \
    "${compile_args[@]}" \
    --batch_size "${BATCH_SIZE:-4}" \
    --grad_accum_steps "$grad_accum" \
    --max_steps "${MAX_STEPS:-9000}" \
    --eval_every "${EVAL_EVERY:-250}" \
    --lr "$lr" \
    --optimizer "$optimizer" \
    --seed "$seed" \
    --lora_r "$lora_r" \
    --lora_alpha "$lora_r" \
    --beta1 "$beta1" \
    --curvature_beta 0.99 \
    --precond_refresh_every 10 \
    --precond_delta "$precond_delta" \
    --polar_method polar_express \
    --muon_ns_steps 8 \
    --cw_picard_iters 1 \
    --cw_nesterov \
    --cw_metric_init "$cw_metric_init" \
    "${solved_args[@]}" \
    --cw_rebalance_every "$cw_rebalance_every" \
    --lr_scheduler_type "$lr_scheduler" \
    --warmup_steps "$warmup_steps" \
    --loss_delta_probe_batches "$loss_delta_probe_batches" \
    "${spectrum_args[@]}" \
    "${probe_fp32_args[@]}" \
    "${sched_args[@]}" \
    "${precond_args[@]}" \
    "${diag_args[@]}" \
    "${init_args[@]}" \
    "${mstep_args[@]}" \
    --optim_diagnostics_every 100 \
    "${ckpt_args[@]}"
