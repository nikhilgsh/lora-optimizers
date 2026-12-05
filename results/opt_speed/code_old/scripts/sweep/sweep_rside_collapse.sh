#!/bin/bash
# r-side spectrum-collapse test (docs/notes/polar_product/r16_metric_slot_investigation.md): is the factor stable-rank
# collapse under learned r-side slots caused by the spectral-norm magnitude rule acting on a non-flat step?
#   Pair 1 (DiMuon chassis, per-factor Frobenius rule, r=256): dimuon-lora vs dimuon-rwhite-lora
#     (DiMuon d side + r-side whitener C_B = B^T diag(p) B / C_A = A diag(q) A^T, power 1/2 in and out of msign).
#   Pair 2 (PoLoRA chassis, r=16): kl-diag-polar-lora --precond factorwise | one-sided with the magnitude rule
#     --cw_fro_magnitude (||dX||_F = lr per factor) in place of rho/sigma_max(W).
# Every run logs event factor_geom (stable rank A/B, balance residual, weak-mode update share) and merged_step
# every merged_every steps (positional 9, default 100). Llama-3.2-1B / OpenMathInstruct-2 packed / batch 4 x grad_accum 4,
# constant lr, no warmup.
#
# Positional args:
#   1: lr  2: optimizer (dimuon-lora | dimuon-rwhite-lora | kl-diag-polar-lora)
#   3: precond (none | factorwise | one-sided)    4: magnitude (spectral | fro; fro only for kl-diag-polar-lora)
#   5: lora_r  6: curvature_beta  7: max_steps  8: eval_every
#   9: merged_every (optional; default 100) -- cadence of merged_step + factor_geom events
[ $# -ge 8 ] || { echo "sweep_rside_collapse: need 8 or 9 positionals, got $#" >&2; exit 2; }
lr=${1:-0}
optimizer=${2:-none}
precond=${3:-none}
magnitude=${4:-none}
lora_r=${5:-0}
curvature_beta=${6:-0}
max_steps=${7:-0}
eval_every=${8:-0}
merged_every=${9:-100}

opt_args=()
case "$optimizer" in
    dimuon-lora|dimuon-rwhite-lora|dimuon-fhm-lora|dimuon-fhm-dm-lora)
        [ "$precond" = "none" ] && [ "$magnitude" = "fro" ] || {
            echo "sweep_rside_collapse: DiMuon arms take precond=none magnitude=fro (DiMuon's own rule)" >&2; exit 2; }
        ;;
    kl-diag-polar-lora)
        case "$precond" in factorwise|one-sided) ;; *) echo "bad precond '$precond'" >&2; exit 2 ;; esac
        case "$magnitude" in
            spectral) mag=(--no-cw_fro_magnitude) ;;
            fro) mag=(--cw_fro_magnitude) ;;
            *) echo "bad magnitude '$magnitude'" >&2; exit 2 ;;
        esac
        # protagonist flags exactly as scripts/sweep/sweep_protagonist_precond.sh (e2_beta2_r16_full_xl)
        opt_args=(--beta1 0.9 --precond_refresh_every 10 --precond_delta 1e-4 --polar_method polar_express
                  --muon_ns_steps 8 --cw_picard_iters 1 --cw_nesterov --precond "$precond" --msign full
                  --precond_method gram_ns --higham_iters 8 "${mag[@]}")
        ;;
    *) echo "sweep_rside_collapse: bad optimizer '$optimizer'" >&2; exit 2 ;;
esac

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/inductor_${USER:-u}_$$}"
compile_args=()
[ "${COMPILE:-1}" = "1" ] && compile_args=(--compile)

ckpt_args=()
if [ -n "${CHECKPOINT_DIR:-}" ]; then
    ckpt_args=(
        --checkpoint_dir "$CHECKPOINT_DIR"
        --resume_from "$CHECKPOINT_DIR"
        --checkpoint_keep_last "${CHECKPOINT_KEEP_LAST:-2}"
    )
    [ -n "${CHECKPOINT_EVERY:-}" ] && ckpt_args+=(--checkpoint_every "$CHECKPOINT_EVERY")
fi

python train_lora.py \
    --model_name meta-llama/Llama-3.2-1B \
    --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32 \
    --data_pipeline_version "${DATA_PIPELINE_VERSION:-packed_v1.1}" \
    --max_seq_length 2048 \
    --attn_implementation sdpa \
    --device cuda \
    --bf16 \
    "${compile_args[@]}" \
    --batch_size 4 \
    --grad_accum_steps 4 \
    --max_steps "$max_steps" \
    --eval_every "$eval_every" \
    --lr "$lr" \
    --lr_scheduler_type constant \
    --warmup_steps 0 \
    --optimizer "$optimizer" \
    --seed 0 \
    --lora_r "$lora_r" \
    --lora_alpha "$lora_r" \
    --curvature_beta "$curvature_beta" \
    "${opt_args[@]}" \
    --log_basic_diagnostics \
    --optim_diagnostics_every 100 \
    --merged_step_every "$merged_every" \
    --factor_geom_log \
    "${ckpt_args[@]}"
