#!/bin/bash
# Two-phase drained-adapter task (river test on the real model, scripts/analysis/real_river_loss.py):
#   phase 1: train P1_STEPS (default 2000) at lr, keep the final checkpoint, save the adapter -> ${CHECKPOINT_DIR}_pre.safetensors
#   phase 2: resume that checkpoint at lr/10 (--resume_override_lr) to P1+P2 steps (default +500), save -> ${CHECKPOINT_DIR}_drained.safetensors
#   then delete the checkpoint dir (only the two adapters are consumed).
# Positional: 1: cell "<lora_r>:<lr>" (rank and rate paired, not a cartesian grid). CHECKPOINT_DIR is injected by submit.sh.
set -eo pipefail
cell=${1:-16:3e-3}
lora_r=${cell%%:*}; lr=${cell##*:}
lr2=$(python3 -c "print(f'{float(\"$lr\")/10:.6g}')")
P1=${P1_STEPS:-2000}; P2=${P2_STEPS:-500}
: "${CHECKPOINT_DIR:?CHECKPOINT_DIR must be set (submit.sh injects it)}"
W=scripts/sweep/sweep_protagonist_generic.sh
args=(kl-diag-polar-lora 0 1e-4 0.9 Qwen/Qwen2.5-0.5B data/openmath_instruct_2_2m_packed_seq2048_qwen25 "$lora_r" gram_ns 1e-12 0 0 none constant 0 0 4 0)
if [ -f "${CHECKPOINT_DIR%/}_pre.safetensors" ] && [ -d "${CHECKPOINT_DIR%/}/ckpt_step$P1" ]; then
    echo "phase 1 already done (pre adapter + ckpt_step$P1 present): skipping to the drain"
else
    MAX_STEPS=$P1 CHECKPOINT_EVERY=$P1 CHECKPOINT_KEEP_LAST=1 KEEP_CHECKPOINTS=1 SAVE_FINAL_ADAPTER=1 bash "$W" "$lr" "${args[@]}"
    mv "${CHECKPOINT_DIR%/}_final_adapter.safetensors" "${CHECKPOINT_DIR%/}_pre.safetensors"
fi
# phase 2 is a new attempt resuming phase 1's checkpoint: a distinct attempt id, or train.py refuses a self-parent lineage
LORA_ATTEMPT_ID="${LORA_ATTEMPT_ID:-drain_task}.drain.$(cat /proc/sys/kernel/random/uuid | tr -d -)" MAX_STEPS=$((P1 + P2)) CHECKPOINT_EVERY=$((P1 + P2)) CHECKPOINT_KEEP_LAST=1 RESUME_OVERRIDE_LR=1 SAVE_FINAL_ADAPTER=1 bash "$W" "$lr2" "${args[@]}"
mv "${CHECKPOINT_DIR%/}_final_adapter.safetensors" "${CHECKPOINT_DIR%/}_drained.safetensors"
[ -f "${CHECKPOINT_DIR%/}_pre.safetensors" ] && [ -f "${CHECKPOINT_DIR%/}_drained.safetensors" ] && rm -rf "$CHECKPOINT_DIR"
echo "DRAIN_TASK_OK cell=$cell pre+drained adapters written"
