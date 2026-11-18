#!/bin/bash
# Short-final-decay branch test (batch 16): how much of Nystrom PoLoRA's mid-run lead over
# PoLoRA survives a decay of only L steps from the midpoint.
#   trunk : the reference run's recorded command, --max_steps 9000 (identical linear schedule),
#           halted after step HALT (default 4500) with that step's full checkpoint KEPT.
#   branch_b16 / branch_b128: resume the trunk's ckpt_step<HALT>, linear decay from the lr in effect
#           there to 0 over L steps (--branch_decay_steps; train.py branch_decay_scheduler), no
#           checkpoints, at grad_accum 4 (batch 16) or 32 (batch 128). The data stream continues at the
#           trunk's position: --resume_replay_original_dataloader skips HALT x 4 (the trunk's accum)
#           microbatches of the original order (--resume_parent_grad_accum_steps 4).
# Reference commands (config event of each log, verbatim except the checkpoint/resume flags):
#   nys    : logs/lowrank_linear_llama32_openmath_r256_k256/run_info/logs/log_1.out
#   polora : logs/rebuttal_lin0_polora_llama32_openmath_r256/run_info/logs/log_1.out
#            (recorded --lr_scheduler_type wsd_linear_1.0 = warmup_stable_decay over the whole run
#            with no warmup = HF linear, same lr at every step; the wsd shorthand is no longer parsed)
# usage: branch_decay_run.sh <nys|polora> <trunk|branch_b16|branch_b128> <ckpt_root> <log_file>
#   env: HALT (4500), L (562), BRANCH_EVAL_EVERY (50), MAX_STEPS (9000),
#        smoke only: SMOKE_EXTRA, CKPT_EVERY, KEEP_LAST, EVAL_EVERY, BRANCH_MAX_STEPS, BRANCH_HALT,
#        EXTRA_ARGS (appended verbatim)
set -eo pipefail
arm=$1; mode=$2; root=$3; log=$4
[ -n "$log" ] || { echo "usage: $0 <nys|polora> <trunk|branch_b16|branch_b128> <ckpt_root> <log_file>" >&2; exit 2; }
TRUNK_ACCUM=4
HALT=${HALT:-4500}; L=${L:-562}; MAX_STEPS=${MAX_STEPS:-9000}
EVAL_EVERY=${EVAL_EVERY:-250}; BRANCH_EVAL_EVERY=${BRANCH_EVAL_EVERY:-50}

common=(--model_name meta-llama/Llama-3.2-1B --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32
  --data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16
  --compile --batch_size 4 --lr 5.5e-2 --lr_scheduler_type linear --warmup_steps 0
  --seed 0 --lora_r 256 --lora_alpha 256 --beta1 0.9 --curvature_beta 0.99 --precond_refresh_every 10
  --precond_delta 1e-4 --polar_method polar_express --muon_ns_steps 8 --cw_picard_iters 1 --cw_nesterov
  --cw_metric_init 1e-12 --precond_method gram_ns --higham_iters 8 --log_basic_diagnostics
  --optim_diagnostics_every 100)
case "$arm" in
  nys)    opt=(--optimizer kl-lowrank-polar-lora --lowrank_rank 256 --lowrank_oversample 64
             --lowrank_refresh_every 200 --no-lowrank_live_spectrum --lowrank_stagger 1
             --lowrank_innovation off --lowrank_state compact) ;;
  polora) opt=(--optimizer kl-diag-polar-lora --cw_rebalance_every 0 --loss_delta_probe_batches 0
             --no-merged_step_spectrum --no-loss_delta_probe_fp32) ;;
  *) echo "unknown arm $arm" >&2; exit 2 ;;
esac

trunk_dir="$root/$arm/trunk"
case "$mode" in
  trunk)
    # checkpoint_every divides HALT; keep_last 1 + --keep_checkpoints leaves exactly ckpt_step<HALT>.
    run=(--grad_accum_steps "$TRUNK_ACCUM" --max_steps "$MAX_STEPS" --eval_every "$EVAL_EVERY" --halt_after_step "$HALT"
         --checkpoint_dir "$trunk_dir" --checkpoint_every "${CKPT_EVERY:-500}"
         --checkpoint_extra_steps "${SMOKE_EXTRA:-$HALT}" --checkpoint_keep_last "${KEEP_LAST:-1}"
         --keep_checkpoints)
    ;;
  branch_b16|branch_b128)
    accum=$TRUNK_ACCUM; [ "$mode" = branch_b128 ] && accum=32
    parent="$trunk_dir/ckpt_step$HALT"
    test -f "$parent/meta.json" || { echo "missing parent checkpoint $parent/meta.json (trunk job failed?)" >&2; exit 3; }
    run=(--grad_accum_steps "$accum" --max_steps "${BRANCH_MAX_STEPS:-$((HALT + L))}"
         --branch_decay_steps "$L" --eval_every "$BRANCH_EVAL_EVERY" --resume_from "$parent"
         --resume_replay_original_dataloader --resume_parent_grad_accum_steps "$TRUNK_ACCUM")
    [ -n "${BRANCH_HALT:-}" ] && run+=(--halt_after_step "$BRANCH_HALT")
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/inductor_${USER:-u}_$$}"
mkdir -p "$(dirname "$log")"
nvidia-smi --query-gpu=name --format=csv,noheader | tee "$log.gpu"
echo "+ python train_lora.py ${common[*]} ${opt[*]} ${run[*]} ${EXTRA_ARGS:-}" >&2
python train_lora.py "${common[@]}" "${opt[@]}" "${run[@]}" ${EXTRA_ARGS:-} | tee "$log"
