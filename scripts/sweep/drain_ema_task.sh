#!/bin/bash
# Drained-adapter task with a weight average and a retained phase-1 checkpoint, for a dense step-size grid
# (docs/notes/sstar_rank_invariance.md §11: S* per rank, the mean-path slope and floor at a shared S, and
# gradient evals of m/N on the step-2000 state).
#   phase 1: train P1_STEPS (default 2000) at lr with the 0.99 weight average (event ema_eval at every eval);
#            save the final adapter -> ${CHECKPOINT_DIR}_pre.safetensors and the average -> ${CHECKPOINT_DIR}_ema_b0.99.safetensors;
#            copy ckpt_step$P1 (optimizer state) -> ${CHECKPOINT_DIR}_p1ckpt for the later gradient evals.
#   phase 2: resume at lr/10 (--resume_override_lr) to P1+P2 steps (default +500) -> ${CHECKPOINT_DIR}_drained.safetensors,
#            then delete the checkpoint dir. ${CHECKPOINT_DIR}_p1ckpt is deleted by the gradient-eval step that consumes it.
# Positional: 1: cell "<lora_r>:<lr>". CHECKPOINT_DIR is injected by submit.sh.
set -eo pipefail
cell=${1:-16:3e-3}
lora_r=${cell%%:*}; lr=${cell##*:}
lr2=$(python3 -c "print(f'{float(\"$lr\")/10:.6g}')")
P1=${P1_STEPS:-2000}; P2=${P2_STEPS:-500}
: "${CHECKPOINT_DIR:?CHECKPOINT_DIR must be set (submit.sh injects it)}"
C=${CHECKPOINT_DIR%/}
W=scripts/sweep/sweep_protagonist_generic.sh
args=(kl-diag-polar-lora 0 1e-4 0.9 Qwen/Qwen2.5-0.5B data/openmath_instruct_2_2m_packed_seq2048_qwen25 "$lora_r" gram_ns 1e-12 0 0 none constant 0 0 4 0)
if [ -f "${C}_pre.safetensors" ] && [ -f "${C}_ema_b0.99.safetensors" ] && [ -d "${C}_p1ckpt/ckpt_step$P1" ]; then
    echo "phase 1 already done: skipping to the drain"
else
    MAX_STEPS=$P1 CHECKPOINT_EVERY=$P1 CHECKPOINT_KEEP_LAST=1 KEEP_CHECKPOINTS=1 SAVE_FINAL_ADAPTER=1 \
      WEIGHT_EMA_BETAS=0.99 SAVE_EMA_ADAPTER="${C}_ema.safetensors" bash "$W" "$lr" "${args[@]}"
    mv "${C}_final_adapter.safetensors" "${C}_pre.safetensors"
    [ -f "${C}_ema_b0.99.safetensors" ] || { echo "MISSING ${C}_ema_b0.99.safetensors"; exit 1; }
    rm -rf "${C}_p1ckpt"; mkdir -p "${C}_p1ckpt"; cp -r "$C/ckpt_step$P1" "${C}_p1ckpt/"
fi
if [ ! -f "${C}_drained.safetensors" ]; then
    # phase 2 is a new attempt resuming phase 1's checkpoint: a distinct attempt id, or train.py refuses a self-parent lineage
    LORA_ATTEMPT_ID="${LORA_ATTEMPT_ID:-drain_ema_task}.drain.$(cat /proc/sys/kernel/random/uuid | tr -d -)" MAX_STEPS=$((P1 + P2)) \
      CHECKPOINT_EVERY=$((P1 + P2)) CHECKPOINT_KEEP_LAST=1 RESUME_OVERRIDE_LR=1 SAVE_FINAL_ADAPTER=1 bash "$W" "$lr2" "${args[@]}"
    mv "${C}_final_adapter.safetensors" "${C}_drained.safetensors"
fi
for f in "${C}_pre.safetensors" "${C}_drained.safetensors" "${C}_ema_b0.99.safetensors" "${C}_p1ckpt/ckpt_step$P1"; do
    [ -e "$f" ] || { echo "MISSING $f"; exit 1; }
done
rm -rf "$C"
echo "DRAIN_EMA_TASK_OK cell=$cell pre, drained, ema adapters and p1 checkpoint written"
