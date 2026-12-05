#!/bin/bash
# GENERIC Dimuon baseline wrapper. `dimuon-lora` = vendored batched reference (third_party/dimuon.py);
# all Dimuon HPs (beta1=0.9 EMA, no clip, fp16 Polar Express, damping 1e-4, bf16 momentum)
# are hardcoded in build_optimizer's adapter, so this wrapper passes none of them.
# Parameterized by model / data_dir / lora_r as trailing positionals (per-cell in params JSON).
#
# Positional args (must match params JSON key order):
#   1: lr  2: optimizer  3: seed  4: model  5: data_dir  6: lora_r  7: lr_scheduler
#   8: grad_accum  9: max_steps  10: eval_every (OPTIONAL — "env" = $GRAD_ACCUM/$MAX_STEPS/$EVAL_EVERY
#      or their defaults 4/9000/250; positional so a batch-size sweep records them as cell params)
#   11: factor_geom (OPTIONAL; 1 = --merged_step_every 100 --factor_geom_log, the rsc_p1b cadence; absent/0 = off)
#   12: beta1 (OPTIONAL; Dimuon's EMA momentum, default 0.9 = the reference default; always passed explicitly)
#   13: merged_fro (OPTIONAL — default 0; 1 = --cw_merged_fro, dimuon-split-lora only (merged Frobenius magnitude
#       rule on DiMuon's directions: ||(alpha/r)(B dA + dB A)||_F = lr per pair), 0 = --no-cw_merged_fro, always explicit)
#   14: hold_frac  15: decay_power (OPTIONAL — default "none"; required, and only accepted, with
#      lr_scheduler=hold_power: lr = peak for t < hold_frac*max_steps, then peak*(1-u)^decay_power)
#  16: sf (OPTIONAL — default off; Schedule-Free spec, "off" or key=val,... e.g. step=polyak,m=1,beta=0.9;
#      needs lr_scheduler constant; rendered by `python -m lora_playground.schedule_free argv`, always explicit)
#  17: warmup_steps (OPTIONAL — default 0; linear lr warmup, update t uses peak*min(1, t/W); accepted only with
#      lr_scheduler hold_power, linear or cosine (HF constant ignores it); always passed explicitly as --warmup_steps)
#  18: dimuon_msign (OPTIONAL — default vendored; vendored = third_party.dimuon._polar_express (fp16, 5 steps), gram =
#      the Nystrom recipe's routine optim.msign_gram_shared (dimuon-lora only); always passed explicitly)
#  19: msign_precision (OPTIONAL — default fp32; fp32 | fp16 | bf16 GEMM operands of the gram routine; must stay fp32
#      with dimuon_msign vendored; always passed explicitly as --msign_precision)
#  20: msign_iters (OPTIONAL — default 5; PolarExpress iterations of the gram routine; always passed explicitly as
#      --muon_ns_steps, which the vendored routine does not read)
# Env TRAIN_LOSS_EVERY (optional): --train_loss_every cadence (train_step events carry lr); unset = train.py default.
lr=${1:-3e-2}
optimizer=${2:-dimuon-lora}
seed=${3:-0}
model=${4:-allenai/OLMo-2-0425-1B}
data_dir=${5:-data/opc_sft_stage2_all_packed_seq2048}
lora_r=${6:-256}
lr_scheduler=${7:-constant}             # HF scheduler name (project default constant; "cosine" for the tuned-cosine comparison)
grad_accum=${8:-env}
max_steps=${9:-env}
eval_every=${10:-env}
factor_geom=${11:-0}
beta1=${12:-0.9}
merged_fro=${13:-0}
case "$merged_fro" in
    1) [ "$optimizer" = "dimuon-split-lora" ] || { echo "sweep_dimuon_generic: merged_fro=1 needs dimuon-split-lora, got '$optimizer'" >&2; exit 2; }
       mfro_args=(--cw_merged_fro) ;;
    0) mfro_args=(--no-cw_merged_fro) ;;
    *) echo "sweep_dimuon_generic: merged_fro must be 0 or 1, got '$merged_fro'" >&2; exit 2 ;;
esac
hold_frac=${14:-none}
decay_power=${15:-none}
sched_args=()
if [ "$lr_scheduler" = "hold_power" ]; then
    if [ "$hold_frac" = "none" ] || [ "$decay_power" = "none" ]; then
        echo "sweep_dimuon_generic: lr_scheduler=hold_power needs hold_frac (14) and decay_power (15)" >&2; exit 2
    fi
    sched_args=(--hold_frac "$hold_frac" --decay_power "$decay_power")
elif [ "$hold_frac" != "none" ] || [ "$decay_power" != "none" ]; then
    echo "sweep_dimuon_generic: hold_frac/decay_power apply to lr_scheduler=hold_power only" >&2; exit 2
fi
[ "$grad_accum" = "env" ] && grad_accum="${GRAD_ACCUM:-4}"
[ "$max_steps" = "env" ] && max_steps="${MAX_STEPS:-9000}"
[ "$eval_every" = "env" ] && eval_every="${EVAL_EVERY:-250}"

# A checkpointed task (CHECKPOINT_DIR set: one per sweep cell, its segments never concurrent) keeps its
# cache on shared storage, keyed by that dir, so a resumed or migrated segment on any node reuses the
# compiled graphs (cold model + optimizer-step compile ~110 s, warm ~8 s). One writer per cache dir, so
# the concurrent-compile corruption above cannot occur. INDUCTOR_CACHE_ROOT moves the root.
if [ -z "${TORCHINDUCTOR_CACHE_DIR:-}" ] && [ -n "${CHECKPOINT_DIR:-}" ]; then
    _ic_key="$(basename "$CHECKPOINT_DIR")_$(printf '%s' "$CHECKPOINT_DIR" | md5sum | cut -c1-12)"
    export TORCHINDUCTOR_CACHE_DIR="${INDUCTOR_CACHE_ROOT:-/mnt/ceph/users/${USER:-u}/inductor_cache}/$_ic_key"
    mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
fi
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/inductor_${USER:-u}_$$}"
compile_args=()
[ "${COMPILE:-1}" = "1" ] && compile_args=(--compile)
# Compiled optimizer step, ON by default for dimuon-lora: reduce-overhead replays the whole step (all shape
# groups) as one CUDA graph (train.py --step_compile_mode; results/timing/recipe_vs_dimuon_final.txt).
# dimuon-split-lora has no compiled path (step_compile.supports_step_compile), so it defaults to eager.
# STEP_COMPILE_MODE=off (or none/eager/0) runs the eager step; any other value is passed as the mode.
if [ "$optimizer" = "dimuon-lora" ]; then
    step_compile_mode="${STEP_COMPILE_MODE:-reduce-overhead}"
else
    step_compile_mode="${STEP_COMPILE_MODE:-off}"
fi
case "$step_compile_mode" in
    off|none|eager|0) ;;
    *) compile_args+=(--step_compile --step_compile_mode "$step_compile_mode") ;;
esac

diag_args=(--log_basic_diagnostics)
[ "${LOG_DIAGNOSTICS:-1}" = "0" ] && diag_args=(--no-log_basic_diagnostics)

# Periodic logging defaults to every 1000 steps (optimizer diagnostics and merged_step; logging only).
# env MERGED_STEP_EVERY / OPTIM_DIAGNOSTICS_EVERY override it (e.g. 100 for dense merged_step series);
# factor_geom=1 keeps its own --merged_step_every 100 unless MERGED_STEP_EVERY is set.
mstep_args=()
if [ -n "${MERGED_STEP_EVERY:-}" ]; then
    mstep_args=(--merged_step_every "$MERGED_STEP_EVERY")
elif [ "$factor_geom" != "1" ]; then
    mstep_args=(--merged_step_every 1000)
fi
[ -n "${TRAIN_LOSS_EVERY:-}" ] && mstep_args+=(--train_loss_every "$TRAIN_LOSS_EVERY")

geom_args=()
case "$factor_geom" in
    1) geom_args=(--merged_step_every 100 --factor_geom_log) ;;
    0) ;;
    *) echo "sweep_dimuon_generic: factor_geom must be 0 or 1, got '$factor_geom'" >&2; exit 2 ;;
esac

ckpt_args=()
if [ -n "${CHECKPOINT_DIR:-}" ]; then
    ckpt_args=(
        --checkpoint_dir "$CHECKPOINT_DIR"
        --resume_from "$CHECKPOINT_DIR"
        --checkpoint_keep_last "${CHECKPOINT_KEEP_LAST:-2}"
    )
    [ -n "${CHECKPOINT_EVERY:-}" ] && ckpt_args+=(--checkpoint_every "$CHECKPOINT_EVERY")
fi

sf=${16:-off}
warmup_steps=${17:-0}
case "$lr_scheduler:$warmup_steps" in
    *:0|hold_power:*|linear:*|cosine:*) ;;
    *) echo "sweep_dimuon_generic: warmup_steps=$warmup_steps needs lr_scheduler hold_power, linear or cosine, got '$lr_scheduler'" >&2; exit 2 ;;
esac
# Schedule-Free outer loop (lora_playground/schedule_free.py): "off" or a comma key=val spec without the sf_
# prefix (e.g. step=polyak,m=1,beta=0.9,warmup_steps=50). Every --schedule_free/--sf_* flag is rendered explicitly.
dimuon_msign=${18:-vendored}
msign_precision=${19:-fp32}
msign_iters=${20:-5}
case "$dimuon_msign:$msign_precision" in
    vendored:fp32|gram:fp32|gram:fp16|gram:bf16) ;;
    *) echo "sweep_dimuon_generic: dimuon_msign (18) / msign_precision (19) must be vendored:fp32 or gram:{fp32,fp16,bf16}, got '$dimuon_msign:$msign_precision'" >&2; exit 2 ;;
esac
if [ "$dimuon_msign" = "gram" ] && [ "$optimizer" != "dimuon-lora" ]; then
    echo "sweep_dimuon_generic: dimuon_msign=gram needs dimuon-lora, got '$optimizer'" >&2; exit 2
fi
case "$msign_iters" in
    ''|*[!0-9]*|0) echo "sweep_dimuon_generic: msign_iters (20) must be a positive integer, got '$msign_iters'" >&2; exit 2 ;;
esac
msign_args=(--dimuon_msign "$dimuon_msign" --msign_precision "$msign_precision" --muon_ns_steps "$msign_iters")
sf_args=($(python -m lora_playground.schedule_free argv "$sf")) || { echo "sweep_dimuon_generic: bad sf spec '$sf'" >&2; exit 2; }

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
    --beta1 "$beta1" \
    --optimizer "$optimizer" \
    --seed "$seed" \
    --lora_r "$lora_r" \
    --lora_alpha "$lora_r" \
    --lr_scheduler_type "$lr_scheduler" \
    --warmup_steps "$warmup_steps" \
    "${sched_args[@]}" \
    "${diag_args[@]}" \
    --optim_diagnostics_every "${OPTIM_DIAGNOSTICS_EVERY:-1000}" \
    "${mfro_args[@]}" \
    "${geom_args[@]}" \
    "${mstep_args[@]}" \
    "${ckpt_args[@]}" \
    "${msign_args[@]}" \
    "${sf_args[@]}"
