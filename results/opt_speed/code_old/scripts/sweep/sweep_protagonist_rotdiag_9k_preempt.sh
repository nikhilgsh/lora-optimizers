#!/bin/bash
# ROTDIAG wrapper: the generic protagonist command (KL-diag + full polar, PE=8, Nesterov)
# plus --basis_refresh_every for kl-rotdiag-polar-lora (P, Q diagonal in an adaptive
# eigenbasis; docs/plans/kron_preconditioner_headroom.md). PREEMPTIBLE 9000-STEP wrapper (checkpoint every 500, keeps checkpoints; a copy of sweep_protagonist_rotdiag_leg_preempt.sh with the default horizon 9000 so submit.sh sizes the wall for it)
# constant LR
# makes legs equivalent to one run. Short legs backfill where a 16h wall cannot.
# Copied from the GENERIC protagonist wrapper (Polar-LoRA): KL-diag + full polar (PolarExpress PE=8)
# + Nesterov momentum (β1), k=1. Parameterized by model / data_dir / lora_r as trailing
# positionals (encoded per-cell in the params JSON) so the cell is captured in the task
# line — env vars do NOT propagate through submit.sh --emit-pending.
#
# Positional args (must match params JSON key order):
#   1: lr  2: optimizer  3: seed  4: precond_delta  5: beta1  6: model  7: data_dir  8: lora_r
#   9: precond_method (OPTIONAL — empty=gram_ns (protagonist default); "eigh"/"higham" override)
#  10: cw_metric_init (OPTIONAL — default "1e-12" = εI branch-free init; "zero"/"ones"/"delta" are ablations)
#  11: cw_solved_rho (OPTIONAL — "1" adds --cw_solved_rho, the solved magnitude rule; default off)
#  12: basis_refresh_every (kl-rotdiag-polar-lora eigenbasis refresh cadence; ignored by other optimizers)
#  13: basis_rank_k (kl-rotdiag-polar-lora: truncate the dense metric to diag + rank k at refresh; 0 = none)
#  14: basis_max_dim (kl-rotdiag-polar-lora: sides wider than this stay diagonal; "none" = rotate every side)
#  15: basis_min_dim (kl-rotdiag-polar-lora: sides narrower than this stay diagonal; "none" = rotate every side)
#  16: basis_freeze_spectrum ("1" = hold the whole metric fixed between basis refreshes)
#  17: basis_split_k (top-k head + isotropic tail, separate msigns; 0 = off)
#  18: basis_share ("input_streams" = one basis per layer for q/k/v inputs and for gate/up inputs; "none" = off)
#  19: basis_sketch_rows (frequent-directions sketch rows replacing the dense EMA; 0 = dense EMA)
#  20: basis_nystrom_cols (Nyström probe columns replacing the dense EMA; 0 = off)
#  21: basis_nystrom_whiten ("1" = Nyström in diagonally whitened coordinates)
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
basis_refresh_every=${12:-50}           # kl-rotdiag-polar-lora eigenbasis refresh cadence (steps)
basis_rank_k=${13:-0}                   # diag + rank-k truncation of the dense metric (0 = none)
basis_max_dim=${14:-none}               # widest side given a dense basis ("none" = all sides)
maxdim_args=()
[ "$basis_max_dim" != "none" ] && maxdim_args=(--basis_max_dim "$basis_max_dim")   # train.py default None = rotate all
basis_min_dim=${15:-none}               # narrowest side given a dense basis ("none" = all sides)
[ "$basis_min_dim" != "none" ] && maxdim_args+=(--basis_min_dim "$basis_min_dim")   # train.py default None = rotate all
basis_freeze_spectrum=${16:-0}          # "1" = hold the whole metric fixed between refreshes
if [ "$basis_freeze_spectrum" = "1" ]; then maxdim_args+=(--basis_freeze_spectrum); else maxdim_args+=(--no-basis_freeze_spectrum); fi
basis_split_k=${17:-0}                  # head size for the head/tail split msign (0 = off)
maxdim_args+=(--basis_split_k "$basis_split_k")
basis_share=${18:-none}                 # "input_streams" = shared input-stream bases ("none" = off)
[ "$basis_share" != "none" ] && maxdim_args+=(--basis_share "$basis_share")
basis_sketch_rows=${19:-0}              # frequent-directions sketch rows (0 = dense EMA)
maxdim_args+=(--basis_sketch_rows "$basis_sketch_rows")
basis_nystrom_cols=${20:-0}             # Nyström probe columns (0 = off)
maxdim_args+=(--basis_nystrom_cols "$basis_nystrom_cols")
basis_nystrom_whiten=${21:-0}           # "1" = whitened Nyström
if [ "$basis_nystrom_whiten" = "1" ]; then maxdim_args+=(--basis_nystrom_whiten); else maxdim_args+=(--no-basis_nystrom_whiten); fi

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

diag_args=(--log_basic_diagnostics)
[ "${LOG_DIAGNOSTICS:-1}" = "0" ] && diag_args=(--no-log_basic_diagnostics)

ckpt_args=()
if [ -n "${CHECKPOINT_DIR:-}" ]; then
    ckpt_args=(
        --checkpoint_dir "$CHECKPOINT_DIR"
        --resume_from "$CHECKPOINT_DIR"
        --checkpoint_keep_last "${CHECKPOINT_KEEP_LAST:-2}"
    )
    # kl-rotdiag-polar-lora carries ~30 GB of optimizer state (two d x d matrices
    # per rotated side), so save every 1000 steps rather than every eval.
    # Preemptible (gpupreempt, --requeue): save every 500 steps so a preemption
    # costs at most ~30 min; the requeued job resumes from the latest checkpoint.
    ckpt_args+=(--checkpoint_every "${CHECKPOINT_EVERY:-500}")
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
    --grad_accum_steps "${GRAD_ACCUM:-4}" \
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
    "${precond_args[@]}" \
    "${diag_args[@]}" \
    --optim_diagnostics_every 100 \
    --basis_refresh_every "$basis_refresh_every" \
    --basis_rank_k "$basis_rank_k" \
    "${maxdim_args[@]}" \
    "${ckpt_args[@]}" \
    --keep_checkpoints
