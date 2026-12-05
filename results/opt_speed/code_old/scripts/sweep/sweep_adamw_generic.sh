#!/bin/bash
# GENERIC AdamW baseline wrapper. Only needed for the empty r128 ladder rung (cell 7);
# every other cell already has AdamW coverage. Parameterized by model / data_dir / lora_r
# as trailing positionals (per-cell in params JSON).
#
# Positional args (must match params JSON key order):
#   1: lr  2: optimizer  3: seed  4: model  5: data_dir  6: lora_r
#   12: grad_accum  13: max_steps  14: eval_every (OPTIONAL — "env" = $GRAD_ACCUM/$MAX_STEPS/$EVAL_EVERY
#      or their defaults 4/9000/250; positional so a batch-size sweep records them as cell params)
#   15: beta2 (OPTIONAL — Adam β₂, default 0.999 = train.py default; a batch-size sweep scales it as 0.999^(B/16))
lr=${1:-3e-4}
optimizer=${2:-adamw}
seed=${3:-0}
model=${4:-allenai/OLMo-2-0425-1B}
data_dir=${5:-data/opc_sft_stage2_all_packed_seq2048}
lora_r=${6:-256}
lr_scheduler=${7:-constant}             # HF scheduler name (project default constant)
loss_delta_probe_batches=${8:-0}     # >0: log per-example held-out loss change of one step (event loss_delta) every merged_step_every steps
merged_step_spectrum=${9:-0}     # 1: also log event merged_spectrum (exact singular values of each pair's merged step)
spectrum_args=(--no-merged_step_spectrum); [ "$merged_step_spectrum" = "1" ] && spectrum_args=(--merged_step_spectrum)
probe_fp32=${10:-0}     # 1: run the loss_delta probe forwards in float32, TF32 off (bf16 probe is rounding-noise dominated)
probe_fp32_args=(--no-loss_delta_probe_fp32); [ "$probe_fp32" = "1" ] && probe_fp32_args=(--loss_delta_probe_fp32)
warmup_steps=${11:-0}               # linear lr warmup steps before the schedule (project default 0)
grad_accum=${12:-env}
max_steps=${13:-env}
eval_every=${14:-env}
[ "$grad_accum" = "env" ] && grad_accum="${GRAD_ACCUM:-4}"
[ "$max_steps" = "env" ] && max_steps="${MAX_STEPS:-9000}"
[ "$eval_every" = "env" ] && eval_every="${EVAL_EVERY:-250}"
beta2=${15:-0.999}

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
    [ -n "${CHECKPOINT_EVERY:-}" ] && ckpt_args+=(--checkpoint_every "$CHECKPOINT_EVERY")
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
    --max_steps "$max_steps" \
    --eval_every "$eval_every" \
    --lr "$lr" \
    --optimizer "$optimizer" \
    --seed "$seed" \
    --lora_r "$lora_r" \
    --lora_alpha "$lora_r" \
    --lr_scheduler_type "$lr_scheduler" \
    --warmup_steps "$warmup_steps" \
    --beta2 "$beta2" \
    --loss_delta_probe_batches "$loss_delta_probe_batches" \
    "${spectrum_args[@]}" \
    "${probe_fp32_args[@]}" \
    "${diag_args[@]}" \
    --optim_diagnostics_every 100 \
    "${ckpt_args[@]}"
