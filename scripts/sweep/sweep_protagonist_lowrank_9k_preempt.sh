#!/bin/bash
# LOWRANK wrapper: the generic protagonist command (KL-diag + full polar, PE=8, Nesterov)
# for kl-lowrank-polar-lora (PoLoRA with a diagonal + rank-k metric per side applied in
# O(r d k); docs/plans/diag_lowrank_polora.md). PREEMPTIBLE 9000-STEP wrapper (checkpoint
# every 500, keeps checkpoints); derived from sweep_protagonist_rotdiag_9k_preempt.sh with
# the basis_* positionals replaced by the lowrank_* ones. Constant LR.
#
# Positional args (generate_task_file.py binds params-JSON keys to these BY NAME; key order is irrelevant,
# and a key absent from the JSON gets the default below; docs/plans/wrapper_named_args.md):
#   1: lr  2: optimizer  3: seed  4: precond_delta  5: beta1  6: model  7: data_dir  8: lora_r
#   9: precond_method (OPTIONAL — empty=gram_ns (protagonist default); "eigh"/"higham" override)
#  10: cw_metric_init (OPTIONAL — default "1e-12")
#  11: cw_solved_rho (OPTIONAL — "1" adds --cw_solved_rho; default off)
#  12: lowrank_rank (rank k of the low-rank metric part per side)
#  13: lowrank_oversample (extra Nyström probe columns p, l = k + p)
#  14: lowrank_refresh_every (steps between re-estimates of U, K)
#  15: lowrank_live_spectrum ("1" = keep K = diag(Uᵀ R U) live between refreshes)
#  16: lowrank_stagger (refresh pairs in this many phases per refresh period; 1 = all at once)
#  17: lowrank_innovation (off | current | previous)
#  18: lowrank_state (fp32 | compact)
#  19: lr_scheduler (OPTIONAL — HF scheduler name; default constant; "cosine" decays to 0 at max_steps)
#  20: max_steps (OPTIONAL — default $MAX_STEPS or 9000; the cosine horizon)
#  21: keep_checkpoints (OPTIONAL — default 1 = retain after a clean finish; 0 = delete on finish)
#  22: warmup_steps (OPTIONAL — default 0)
#  23: grad_accum  24: eval_every (OPTIONAL — "env" = $GRAD_ACCUM/$EVAL_EVERY or defaults 4/250;
#      positional so a batch-size sweep records them as cell params)
#  25: curvature_beta (OPTIONAL — default 0.99; EMA of the P/Q metric and Nyström sketch; a batch-size
#      sweep scales it as 0.99^(B/16) to keep its half-life in samples)
#  26: precond_refresh_every (OPTIONAL — default 10; read only on the precond_method=eigh path, so inert under
#      the default gram_ns: the rank-k cadence is lowrank_refresh_every (14). Kept for old params' key order)
#  27: center_stats (OPTIONAL — default 0; 1 = --cw_center_stats, 0 = --no-cw_center_stats, always explicit)
#  28: merged_fro (OPTIONAL — default 0; 1 = --cw_merged_fro (merged Frobenius magnitude rule:
#      ||(alpha/r)(B dA + dB A)||_F = lr per pair), 0 = --no-cw_merged_fro, always explicit)
#  29: precond (OPTIONAL — default product; product | one-sided (C_B = C_A = I_r, the d-side
#      diag + rank-k metric unchanged); always passed explicitly as --precond)
#  30: hold_frac  31: decay_power (OPTIONAL — default "none"; required, and only accepted, with
#      lr_scheduler=hold_power: lr = peak for t < hold_frac*max_steps, then peak*(1-u)^decay_power)
#  32: rside_switch_frac (OPTIONAL — default "none" = off; F in [0,1] runs precond=product for the first
#      round(F*max_steps) steps, then one-sided; requires precond=product; always passed explicitly as
#      --cw_rside_switch_frac)
#  33: rside_estimator  34: rside_direction (OPTIONAL — default "none" = what precond implies; product |
#      identity: the r-side slots in the p/q estimator + low-rank sketch, resp. in the direction; always
#      passed explicitly)
#  35: rside_switch_kind (OPTIONAL — default both; both | direction | ramp: what changes after step S of 32)
#  36: rside_ramp_steps (OPTIONAL — default 0; R of the ramp kind)
#  37: branch_from (OPTIONAL — default none; a ckpt_step{N} dir of ANOTHER run: --resume_from it with
#      --resume_branch --resume_replay_original_dataloader (same data stream as an uninterrupted run);
#      no checkpoint dir of its own; refuses to start if the dir is not a checkpoint)
#  38: halt_after_step (OPTIONAL — default none; --halt_after_step, the lr schedule stays max_steps')
#  39: eval_extra_steps (OPTIONAL — default none; comma list, --eval_extra_steps)
#  40: checkpoint_keep_fracs (OPTIONAL — default none; overrides env CHECKPOINT_KEEP_FRACS below)
#  41: lowrank_refresh_warmup (OPTIONAL — default 0; 1 = --lowrank_refresh_warmup (also refresh the rank-k part
#      at steps 1, 2, 4, ... below lowrank_refresh_every), 0 = --no-lowrank_refresh_warmup, always explicit)
#  42: fused_lora (OPTIONAL — default off; off | bf16 | fp32: lorakit.layers.fused_lora autograd Functions for
#      the Llama attention/MLP LoRA projections; always passed explicitly as --fused_lora)
#  43: head_split_msign (OPTIONAL — default off; off | qk: per-attention-head msign of the q_proj/k_proj B direction,
#      eager optimizer step only (set STEP_COMPILE_MODE=off); always passed explicitly as --head_split_msign)
#  44: head_block_base (OPTIONAL — default off; off | on: head-block-diagonal base under the Nystrom rank-k part on the
#      q/k/v_proj B and o_proj A sides, needs precond one-sided; eager optimizer step only (set STEP_COMPILE_MODE=off);
#      always passed explicitly as --head_block_base)
#  45: sf (OPTIONAL — default off; Schedule-Free spec, "off" or key=val,... e.g. step=polyak,m=1,beta=0.9;
#      needs lr_scheduler constant; rendered by `python -m lora_playground.schedule_free argv`, always explicit)
#  46: lowrank_floor_ref (OPTIONAL — default diag_max; diag_max | lambda_max | prequential: the d-side metric's damping
#      floor is delta x max diag, delta x lambda_max of the full diag + rank-k metric, or a ridge c per pair side
#      chosen from held-out gradients (needs precond one-sided); always passed explicitly as
#      --lowrank_floor_ref)
#  47: lowrank_floor_pq_every (OPTIONAL — default 1; N >= 1: with lowrank_floor_ref=prequential the ridge selector
#      observes the gradient only on steps t % N == 0; always passed explicitly as --lowrank_floor_pq_every)
#  48: lowrank_refresh_every_frac (OPTIONAL — default none; F > 0 refreshes U, K every max(1, round(F*max_steps))
#      steps instead of positional 14; then 14 must be empty or its default 200 (the task generator writes the
#      default literally), any other value exits 2. Always passed explicitly: --lowrank_refresh_every_frac none plus
#      --lowrank_refresh_every N, or --lowrank_refresh_every_frac F alone)
#  49: cw_rside_whiten (OPTIONAL — default msign; expected_gram = L^-1/2 M S, the EMA r x r Gram of the whitened
#      gradients plus a held-out ridge, in place of msign; needs precond one-sided + merged_fro and the eager step
#      (STEP_COMPILE_MODE=off); always passed explicitly as --cw_rside_whiten)
#  50: lowrank_dside_power (OPTIONAL — default 1; 1 | 0.5: net d-side power of the direction, 1 = msign(M S) Sᵀ with
#      S Sᵀ = Q̂^-1 (today), 0.5 = DiMuon's split S½ = D^-1/4 (I + U(K^-1/4 - I)Uᵀ); always passed explicitly as
#      --lowrank_dside_power)
#  51: lowrank_refresh_core (OPTIONAL — default ns; eigh | ns: how a Nystrom refresh forms the rank-k part, eigh = top-k
#      eigenpairs of the l x l Ritz matrix, ns = eigendecomposition-free subspace iteration + k x k matrix core with a
#      Gram-NS inverse sqrt; always passed explicitly as --lowrank_refresh_core)
#  52: msign_precision (OPTIONAL — default fp32; fp32 | fp16 | bf16: GEMM operand precision of the paired Gram-space
#      PolarExpress msign, optim.msign_gram_shared; fp32 = today; always passed explicitly as --msign_precision)
#  53: msign_iters (OPTIONAL — default 6; PolarExpress iterations of the msign, 6 = today, 5 = DiMuon's count; always
#      passed explicitly as --muon_ns_steps)
#  54: lora_init_a_scale (OPTIONAL — default 1; multiplier on the LoRA A init, or on the balanced scale when 55 is
#      balanced; always passed explicitly as --lora_init_a_scale)
#  55: lora_init_a_rule (OPTIONAL — default none; none | balanced: A0 x sqrt(lr / (scaling sigma^2 d_in sqrt r)), so
#      ||A0|| = ||B_1|| after the first merged-Frobenius step; always passed explicitly as --lora_init_a_rule)
#  56: lowrank_sketch_stride (OPTIONAL — default 2; positive integer: update the Nystrom sketch on every s-th step only;
#      always passed explicitly as --lowrank_sketch_stride)
# Env MERGED_STEP_EVERY (optional): --merged_step_every cadence; unset = 1000.
# Env OPTIM_DIAGNOSTICS_EVERY (optional): --optim_diagnostics_every cadence; unset = 1000.
# Env TRAIN_LOSS_EVERY (optional): --train_loss_every cadence (train_step events carry lr); unset = train.py default.
# Env CHECKPOINT_KEEP_FRACS (optional, needs CHECKPOINT_DIR): --checkpoint_keep_fracs (e.g. 0.1,0.25,0.5,0.75,1.0),
#   full checkpoints at those fractions of max_steps kept past pruning and the clean-finish cleanup.
# Env PERSIST_PROBE_MODULES (optional, needs CHECKPOINT_KEEP_FRACS): --persist_probe_modules (step-Gram probe).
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
lowrank_rank=${12:-$lora_r}             # rank k of the metric's low-rank part (default k = r)
lowrank_oversample=${13:-64}            # extra Nyström probe columns
lowrank_refresh_every=${14:-200}        # steps between re-estimates of U, K
lowrank_live_spectrum=${15:-0}          # "1" = live K between refreshes
live_args=(--no-lowrank_live_spectrum)
[ "$lowrank_live_spectrum" = "1" ] && live_args=(--lowrank_live_spectrum)
lowrank_stagger=${16:-1}                # refresh phases per period
lowrank_innovation=${17:-off}           # off | current | previous (newest EMA sample in the step's metric)
lowrank_state=${18:-fp32}               # fp32 (default: the ns refresh core needs it) | compact (int8 U, bf16 sketch)
lr_scheduler=${19:-constant}            # HF scheduler name (project default constant)
max_steps=${20:-${MAX_STEPS:-9000}}     # training horizon (= cosine decay length)
keep_checkpoints=${21:-1}               # 1 = --keep_checkpoints (legacy default), 0 = rolling, deleted on clean finish
keep_args=(); [ "$keep_checkpoints" = "1" ] && keep_args=(--keep_checkpoints)
warmup_steps=${22:-0}               # linear lr warmup steps before the schedule (project default 0)
grad_accum=${23:-env}
eval_every=${24:-env}
[ "$grad_accum" = "env" ] && grad_accum="${GRAD_ACCUM:-4}"
[ "$eval_every" = "env" ] && eval_every="${EVAL_EVERY:-250}"
curvature_beta=${25:-0.99}
precond_refresh_every=${26:-10}
center_stats=${27:-0}
case "$center_stats" in
    1) center_args=(--cw_center_stats) ;;
    0) center_args=(--no-cw_center_stats) ;;
    *) echo "sweep_protagonist_lowrank_9k_preempt: center_stats must be 0 or 1, got '$center_stats'" >&2; exit 2 ;;
esac
merged_fro=${28:-0}
case "$merged_fro" in
    1) mfro_args=(--cw_merged_fro) ;;
    0) mfro_args=(--no-cw_merged_fro) ;;
    *) echo "sweep_protagonist_lowrank_9k_preempt: merged_fro must be 0 or 1, got '$merged_fro'" >&2; exit 2 ;;
esac
precond=${29:-product}
case "$precond" in
    product|one-sided) ;;
    *) echo "sweep_protagonist_lowrank_9k_preempt: precond must be product or one-sided, got '$precond'" >&2; exit 2 ;;
esac
hold_frac=${30:-none}
decay_power=${31:-none}
sched_args=()
if [ "$lr_scheduler" = "hold_power" ]; then
    if [ "$hold_frac" = "none" ] || [ "$decay_power" = "none" ]; then
        echo "sweep_protagonist_lowrank_9k_preempt: lr_scheduler=hold_power needs hold_frac (30) and decay_power (31)" >&2; exit 2
    fi
    sched_args=(--hold_frac "$hold_frac" --decay_power "$decay_power")
elif [ "$hold_frac" != "none" ] || [ "$decay_power" != "none" ]; then
    echo "sweep_protagonist_lowrank_9k_preempt: hold_frac/decay_power apply to lr_scheduler=hold_power only" >&2; exit 2
fi
rside_switch_frac=${32:-none}
if [ "$rside_switch_frac" != "none" ] && [ "$precond" != "product" ]; then
    echo "sweep_protagonist_lowrank_9k_preempt: rside_switch_frac (32) requires precond=product, got '$precond'" >&2; exit 2
fi
rside_estimator=${33:-none}
rside_direction=${34:-none}
rside_switch_kind=${35:-both}
rside_ramp_steps=${36:-0}
branch_from=${37:-none}
halt_after_step=${38:-none}
eval_extra_steps=${39:-none}
checkpoint_keep_fracs=${40:-none}
[ "$checkpoint_keep_fracs" != "none" ] && CHECKPOINT_KEEP_FRACS="$checkpoint_keep_fracs"
lowrank_refresh_warmup=${41:-0}
case "$lowrank_refresh_warmup" in
    1) rwarm_args=(--lowrank_refresh_warmup) ;;
    0) rwarm_args=(--no-lowrank_refresh_warmup) ;;
    *) echo "sweep_protagonist_lowrank_9k_preempt: lowrank_refresh_warmup (41) must be 0 or 1, got '$lowrank_refresh_warmup'" >&2; exit 2 ;;
esac
fused_lora=${42:-off}
case "$fused_lora" in
    off|bf16|fp32) ;;
    *) echo "sweep_protagonist_lowrank_9k_preempt: fused_lora (42) must be off, bf16 or fp32, got '$fused_lora'" >&2; exit 2 ;;
esac
head_split_msign=${43:-off}
case "$head_split_msign" in
    off|qk) ;;
    *) echo "sweep_protagonist_lowrank_9k_preempt: head_split_msign (43) must be off or qk, got '$head_split_msign'" >&2; exit 2 ;;
esac
head_block_base=${44:-off}
case "$head_block_base" in
    off|on) ;;
    *) echo "sweep_protagonist_lowrank_9k_preempt: head_block_base (44) must be off or on, got '$head_block_base'" >&2; exit 2 ;;
esac
lowrank_floor_ref=${46:-diag_max}
case "$lowrank_floor_ref" in
    diag_max|lambda_max|prequential) ;;
    *) echo "sweep_protagonist_lowrank_9k_preempt: lowrank_floor_ref (46) must be diag_max, lambda_max or prequential, got '$lowrank_floor_ref'" >&2; exit 2 ;;
esac
lowrank_floor_pq_every=${47:-1}
case "$lowrank_floor_pq_every" in
    ''|*[!0-9]*|0) echo "sweep_protagonist_lowrank_9k_preempt: lowrank_floor_pq_every (47) must be an integer >= 1, got '$lowrank_floor_pq_every'" >&2; exit 2 ;;
esac
lowrank_refresh_every_frac=${48:-none}
if [ "$lowrank_refresh_every_frac" = "none" ]; then
    refresh_args=(--lowrank_refresh_every "$lowrank_refresh_every" --lowrank_refresh_every_frac none)
else
    if [ "$lowrank_refresh_every" != "200" ]; then
        echo "sweep_protagonist_lowrank_9k_preempt: lowrank_refresh_every_frac (48) '$lowrank_refresh_every_frac' conflicts with lowrank_refresh_every (14) '$lowrank_refresh_every'" >&2; exit 2
    fi
    refresh_args=(--lowrank_refresh_every_frac "$lowrank_refresh_every_frac")
fi
cw_rside_whiten=${49:-msign}
case "$cw_rside_whiten" in
    msign|expected_gram) ;;
    *) echo "sweep_protagonist_lowrank_9k_preempt: cw_rside_whiten (49) must be msign or expected_gram, got '$cw_rside_whiten'" >&2; exit 2 ;;
esac
lowrank_dside_power=${50:-1}
case "$lowrank_dside_power" in
    1|1.0) lowrank_dside_power=1.0 ;;
    0.5) ;;
    *) echo "sweep_protagonist_lowrank_9k_preempt: lowrank_dside_power (50) must be 1 or 0.5, got '$lowrank_dside_power'" >&2; exit 2 ;;
esac
lowrank_refresh_core=${51:-ns}
case "$lowrank_refresh_core" in
    eigh|ns) ;;
    *) echo "sweep_protagonist_lowrank_9k_preempt: lowrank_refresh_core (51) must be eigh or ns, got '$lowrank_refresh_core'" >&2; exit 2 ;;
esac
msign_precision=${52:-fp32}
case "$msign_precision" in
    fp32|fp16|bf16) ;;
    *) echo "sweep_protagonist_lowrank_9k_preempt: msign_precision (52) must be fp32, fp16 or bf16, got '$msign_precision'" >&2; exit 2 ;;
esac
msign_iters=${53:-6}
case "$msign_iters" in
    ''|*[!0-9]*|0) echo "sweep_protagonist_lowrank_9k_preempt: msign_iters (53) must be a positive integer, got '$msign_iters'" >&2; exit 2 ;;
esac
rside_args=(--cw_rside_estimator "$rside_estimator" --cw_rside_direction "$rside_direction"
            --cw_rside_switch_kind "$rside_switch_kind" --cw_rside_ramp_steps "$rside_ramp_steps")
lora_init_a_scale=${54:-1}
lora_init_a_rule=${55:-none}
lowrank_sketch_stride=${56:-2}
case "$lowrank_sketch_stride" in
    ''|*[!0-9]*|0) echo "sweep_protagonist_lowrank_9k_preempt: lowrank_sketch_stride (56) must be a positive integer, got '$lowrank_sketch_stride'" >&2; exit 2 ;;
esac
case "$lora_init_a_rule" in
    none|balanced) ;;
    *) echo "sweep_protagonist_lowrank_9k_preempt: lora_init_a_rule (55) must be none or balanced, got '$lora_init_a_rule'" >&2; exit 2 ;;
esac
extra_args=()
[ "$halt_after_step" != "none" ] && extra_args+=(--halt_after_step "$halt_after_step")
[ "$eval_extra_steps" != "none" ] && extra_args+=(--eval_extra_steps "$eval_extra_steps")
if [ "$branch_from" != "none" ] && { [ ! -f "$branch_from/meta.json" ] || [ ! -f "$branch_from/_COMPLETE.json" ]; }; then
    echo "sweep_protagonist_lowrank_9k_preempt: branch_from (37) '$branch_from' is not a complete checkpoint (meta.json + _COMPLETE.json)" >&2; exit 2
fi
# Periodic logging defaults to every 1000 steps (optimizer diagnostics and merged_step): logging only,
# ~5 s per diagnostics step on this arm. Set OPTIM_DIAGNOSTICS_EVERY / MERGED_STEP_EVERY (e.g. 100) for a
# run whose analysis needs denser merged_step / optim_step series (fsl_fit S-FSL, sstar_collapse).
mstep_args=(--merged_step_every "${MERGED_STEP_EVERY:-1000}")
[ -n "${TRAIN_LOSS_EVERY:-}" ] && mstep_args+=(--train_loss_every "$TRAIN_LOSS_EVERY")

solved_args=()
[ "$cw_solved_rho" = "1" ] && solved_args=(--cw_solved_rho)

# Inverse-sqrt method. Default gram_ns (protagonist). Pass an explicit "eigh"/"higham" at
# positional 9 to override. An empty positional 9 also gives gram_ns (${9:-gram_ns} substitutes
# for empty as well as unset), so the train.py None -> eigh fallthrough is unreachable here.
# --higham_iters (env HIGHAM_ITERS, default 8) is also gram_ns's Newton-Schulz iteration count.
precond_args=()
[ -n "$precond_method" ] && precond_args=(--precond_method "$precond_method" --higham_iters "${HIGHAM_ITERS:-8}")

# Per-task torch.compile cache dir: disBatch co-locates tasks on a node; a SHARED
# inductor/AOTAutograd cache gets corrupted by concurrent compiles (JSONDecodeError
# in AOTAutogradCache.load at startup). $$ (task PID) isolates each task's cache.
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
# Compiled optimizer step, ON by default: reduce-overhead replays the normal step as one CUDA graph
# (train.py --step_compile_mode; loss-identical to eager, results/timing/recipe_vs_dimuon_final.txt).
# STEP_COMPILE_MODE=off (or none/eager/0) runs the eager step; any other value is passed as the mode.
step_compile_mode="${STEP_COMPILE_MODE:-reduce-overhead}"
case "$step_compile_mode" in
    off|none|eager|0) ;;
    *) compile_args+=(--step_compile --step_compile_mode "$step_compile_mode") ;;
esac

diag_args=(--log_basic_diagnostics)
[ "${LOG_DIAGNOSTICS:-1}" = "0" ] && diag_args=(--no-log_basic_diagnostics)

ckpt_args=()
if [ -n "${CHECKPOINT_DIR:-}" ]; then
    ckpt_args=(
        --checkpoint_dir "$CHECKPOINT_DIR"
        --resume_from "$CHECKPOINT_DIR"
        --checkpoint_keep_last "${CHECKPOINT_KEEP_LAST:-2}"
    )
        # Preemptible (gpupreempt, --requeue): save every 500 steps so a preemption
    # costs at most ~30 min; the requeued job resumes from the latest checkpoint.
    ckpt_args+=(--checkpoint_every "${CHECKPOINT_EVERY:-500}")
    [ -n "${CHECKPOINT_KEEP_FRACS:-}" ] && ckpt_args+=(--checkpoint_keep_fracs "$CHECKPOINT_KEEP_FRACS")
    [ -n "${PERSIST_PROBE_MODULES:-}" ] && ckpt_args+=(--persist_probe_modules "$PERSIST_PROBE_MODULES")
fi
if [ "$branch_from" != "none" ]; then
    # A branch resumes ANOTHER run's checkpoint and writes none of its own.
    ckpt_args=(--resume_from "$branch_from" --resume_branch --resume_replay_original_dataloader)
    # Env BRANCH_CHECKPOINT_DIR (optional, analysis replays): the branch also saves its own checkpoints there,
    # all kept, at --checkpoint_every ${CHECKPOINT_EVERY:-100000} and the steps in env CHECKPOINT_EXTRA_STEPS.
    if [ -n "${BRANCH_CHECKPOINT_DIR:-}" ]; then
        ckpt_args+=(--checkpoint_dir "$BRANCH_CHECKPOINT_DIR" --checkpoint_keep_last 0 --keep_checkpoints
                    --checkpoint_every "${CHECKPOINT_EVERY:-100000}")
        [ -n "${CHECKPOINT_EXTRA_STEPS:-}" ] && ckpt_args+=(--checkpoint_extra_steps "$CHECKPOINT_EXTRA_STEPS")
    fi
fi

sf=${45:-off}
# Schedule-Free outer loop (lora_playground/schedule_free.py): "off" or a comma key=val spec without the sf_
# prefix (e.g. step=polyak,m=1,beta=0.9,warmup_steps=50). Every --schedule_free/--sf_* flag is rendered explicitly.
sf_args=($(python -m lora_playground.schedule_free argv "$sf")) || { echo "sweep_protagonist_lowrank_9k_preempt: bad sf spec '$sf'" >&2; exit 2; }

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
    --lr_scheduler_type "$lr_scheduler" \
    "${sched_args[@]}" \
    --warmup_steps "$warmup_steps" \
    --optimizer "$optimizer" \
    --seed "$seed" \
    --lora_r "$lora_r" \
    --lora_alpha "$lora_r" \
    --beta1 "$beta1" \
    --curvature_beta "$curvature_beta" \
    --precond_refresh_every "$precond_refresh_every" \
    --precond_delta "$precond_delta" \
    --polar_method polar_express \
    --muon_ns_steps "$msign_iters" \
    --lora_init_a_scale "$lora_init_a_scale" \
    --lora_init_a_rule "$lora_init_a_rule" \
    --msign_precision "$msign_precision" \
    --cw_picard_iters 1 \
    --cw_nesterov \
    --cw_metric_init "$cw_metric_init" \
    "${solved_args[@]}" \
    "${precond_args[@]}" \
    "${diag_args[@]}" \
    --optim_diagnostics_every "${OPTIM_DIAGNOSTICS_EVERY:-1000}" \
    --lowrank_rank "$lowrank_rank" \
    --lowrank_oversample "$lowrank_oversample" \
    "${refresh_args[@]}" \
    "${live_args[@]}" \
    "${rwarm_args[@]}" \
    --fused_lora "$fused_lora" \
    --head_split_msign "$head_split_msign" \
    --head_block_base "$head_block_base" \
    --lowrank_floor_ref "$lowrank_floor_ref" \
    --lowrank_floor_pq_every "$lowrank_floor_pq_every" \
    --lowrank_dside_power "$lowrank_dside_power" \
    --cw_rside_whiten "$cw_rside_whiten" \
    --lowrank_refresh_core "$lowrank_refresh_core" \
    --lowrank_sketch_stride "$lowrank_sketch_stride" \
    --lowrank_stagger "$lowrank_stagger" \
    --lowrank_innovation "$lowrank_innovation" \
    --lowrank_state "$lowrank_state" \
    "${center_args[@]}" \
    "${mfro_args[@]}" \
    --precond "$precond" \
    --cw_rside_switch_frac "$rside_switch_frac" \
    "${rside_args[@]}" \
    "${extra_args[@]}" \
    "${mstep_args[@]}" \
    "${ckpt_args[@]}" \
    "${keep_args[@]}" \
    "${sf_args[@]}"
