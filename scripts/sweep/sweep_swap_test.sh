#!/bin/bash
# Step-size swap test (docs/notes/shared_step_size.md, open question 4): does the loss offset a run
# carries at the swap step come from a stationary floor (shed after swapping to η*) or from the early
# trajectory (kept)? Phase 1 trains `swap_step` steps at lr1 and keeps its checkpoint; phase 2 resumes
# that checkpoint at lr2 (--resume_override_lr) for AFTER_STEPS more steps, eval every 125 so the
# 250-multiples line up with the un-swapped references, merged-step size logged every 10 steps.
# Flags copied from the reference runs' recorded commands (e3_fp32probe_polora_full_r256 at
# lr 1.16e-2, e3_lossdelta_adamw_llama32_openmath_r256 at lr 7.6e-5) minus their loss probes.
# One positional "cell" = optimizer:lr1:lr2:swap_step[:rank], because the cells are specific tuples,
# not a Cartesian product; rank defaults to 256 (alpha = rank). Llama-3.2-1B / OpenMathInstruct-2
# packed_v1.1 / full batch.
cell=${1:-kl-diag-polar-lora:0.003:0.0116:1000}
IFS=: read -r optimizer lr1 lr2 swap_step rank <<< "$cell"
rank=${rank:-256}
after=${AFTER_STEPS:-2000}

common=(
    --model_name meta-llama/Llama-3.2-1B
    --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32
    --data_pipeline_version packed_v1.1
    --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16
    --batch_size 4 --grad_accum_steps 4 --seed 0
    --lora_r "$rank" --lora_alpha "$rank"
    --optimizer "$optimizer" --lr_scheduler_type constant
    --log_basic_diagnostics --optim_diagnostics_every 100
)
[ "${COMPILE:-1}" = "1" ] && common+=(--compile)
case "$optimizer" in
    kl-diag-polar-lora)
        common+=(--beta1 0.9 --curvature_beta 0.99 --precond_refresh_every 10 --precond_delta 1e-4
                 --polar_method polar_express --muon_ns_steps 8 --cw_picard_iters 1 --cw_nesterov
                 --cw_metric_init 1e-12 --cw_rebalance_every 0 --precond_method gram_ns --higham_iters 8) ;;
    adamw) ;;
    *) echo "sweep_swap_test.sh: no flag set for optimizer '$optimizer'" >&2; exit 2 ;;
esac

ckpt_args=()
if [ -n "${CHECKPOINT_DIR:-}" ]; then
    ckpt_args=(
        --checkpoint_dir "$CHECKPOINT_DIR"
        --resume_from "$CHECKPOINT_DIR"
        --checkpoint_keep_last 2
        --keep_checkpoints
    )
else
    echo "sweep_swap_test.sh: CHECKPOINT_DIR is required (phase 2 resumes phase 1's checkpoint)" >&2; exit 2
fi
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/inductor_${USER:-u}_$$}"

# Phase 2 writes its own log next to this task's stdout file (log_NN_phase2.out), so each phase is
# one config event + one trajectory for the readers.
out=$(readlink -f /proc/$$/fd/1 2>/dev/null || true)
err=$(readlink -f /proc/$$/fd/2 2>/dev/null || true)
phase2_out=/dev/stdout; phase2_err=/dev/stderr
case "$out" in *.out) phase2_out="${out%.out}_phase2.out";; esac
case "$err" in *.err) phase2_err="${err%.err}_phase2.err";; esac

# Phase 1: swap_step steps at lr1, checkpoint kept. Skipped on a restart that already has it.
if [ ! -d "$CHECKPOINT_DIR/ckpt_step${swap_step}" ]; then
    python train_lora.py "${common[@]}" "${ckpt_args[@]}" \
        --lr "$lr1" --max_steps "$swap_step" --eval_every 250
else
    echo "phase 1 skipped: $CHECKPOINT_DIR/ckpt_step${swap_step} already exists (its log is in log_N.out.resume_*)"
fi
[ -d "$CHECKPOINT_DIR/ckpt_step${swap_step}" ] || { echo "phase 1 left no ckpt_step${swap_step} in $CHECKPOINT_DIR" >&2; exit 3; }

# Phase 2: resume at lr2. A restarted phase 2 resumes its own latest checkpoint instead.
resume_src="$CHECKPOINT_DIR/ckpt_step${swap_step}"
if ls "$CHECKPOINT_DIR/phase2"/ckpt_step* >/dev/null 2>&1; then resume_src="$CHECKPOINT_DIR/phase2"; fi
# The task line exports LORA_ATTEMPT_ID / LORA_CHECKPOINT_IDENTITY for phase 1 (lora_playground/submission.py);
# phase 2 must present a different identity or train.py's lineage guard sees a self-parent resume.
LORA_ATTEMPT_ID="${LORA_ATTEMPT_ID:+${LORA_ATTEMPT_ID}:phase2}" \
LORA_CHECKPOINT_IDENTITY="${LORA_CHECKPOINT_IDENTITY:+${LORA_CHECKPOINT_IDENTITY}/phase2}" \
python train_lora.py "${common[@]}" \
    --checkpoint_dir "$CHECKPOINT_DIR/phase2" --resume_from "$resume_src" --checkpoint_keep_last 2 \
    --resume_override_lr --lr "$lr2" --max_steps "$((swap_step + after))" \
    --eval_every 125 --merged_step_every 10 \
    > "$phase2_out" 2> "$phase2_err"
