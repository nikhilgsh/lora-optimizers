#!/bin/bash
# One cell of dense_h2h: the explicit dense damped-inverse d-side metric (--lowrank_dense_ref, mean-referenced damping
# θ = c · tr(Td) / d, power p) head-to-head against polon (kl-lowrank-polar-lora) on polon's B128 WSD50 protocol, FROM
# SCRATCH, 1125 steps. The command is the polon trunk's (logs/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_
# b128, commit c0dab2b9: lr 0.14 / 0.2 / 0.28 -> finals 0.34691 / 0.34578 / 0.34743, eager optimizer step, no
# --step_compile) minus its checkpoint / persistence-probe flags, plus
#   --lowrank_dense_ref --lowrank_dense_damping_ref mean --lowrank_dense_damping <c> --lowrank_dense_power <p>.
# No checkpoints (NO_CHECKPOINTS): the dense state is 2 d x d fp32 per side (~29 GB per checkpoint for Llama-3.2-1B
# all-linear r256), and a resume without it would seed the dense metric from polon's (`_dense_after_load`), the
# confound this from-scratch protocol removes. A lost cell is rerun from step 0.
# The dense step is eager-only (LowRankCurvatureWhitenLoRA.enable_step_compile refuses lowrank_dense_ref), as was the
# paired polon trunk's step; the model forward/backward is compiled (--compile) in both.
# Usage: run_cell.sh <lr> <c> <p> <tag>
# Smoke-only overrides (unset in production): MAX_STEPS EVAL_EVERY HALT_AFTER OUT_DIR (DREF: damping reference, default mean; production may set trace)
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
set -eo pipefail
LR=${1:?lr}; C=${2:?c}; P=${3:?p}; TAG=${4:?tag}
export PYTHONUNBUFFERED=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false HF_HOME=/mnt/home/nghosh/ceph/hf_cache
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export NO_CHECKPOINTS=1
MAX_STEPS=${MAX_STEPS:-1125}
EVAL_EVERY=${EVAL_EVERY:-125}
GROUP=dense_h2h_llama32_openmath_r256_b128
OUT_DIR=${OUT_DIR:-/mnt/home/nghosh/lora/logs/$GROUP/run_info/logs}
mkdir -p "$OUT_DIR"
cd /mnt/home/nghosh/lora
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_dense_h2h_${TAG}
argv=(
    --model_name meta-llama/Llama-3.2-1B --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32
    --data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 --compile
    --batch_size 4 --grad_accum_steps 32 --max_steps "$MAX_STEPS" --eval_every "$EVAL_EVERY"
    --lr "$LR" --lr_scheduler_type hold_power --hold_frac 0.5 --decay_power 1 --warmup_steps 0
    --optimizer kl-lowrank-polar-lora --seed 0 --lora_r 256 --lora_alpha 256 --beta1 0.9 --curvature_beta 0.99
    --precond_refresh_every 10 --precond_delta 1e-4 --polar_method polar_express --muon_ns_steps 8 --cw_picard_iters 1
    --cw_nesterov --cw_metric_init 1e-12 --precond_method gram_ns --higham_iters 8
    --log_basic_diagnostics --optim_diagnostics_every 100
    --lowrank_rank 256 --lowrank_oversample 64 --lowrank_refresh_every 200 --no-lowrank_live_spectrum
    --lowrank_stagger 1 --lowrank_innovation off --lowrank_state compact --no-cw_center_stats --cw_merged_fro
    --precond one-sided --cw_rside_switch_frac none
)
# C=polon: same-commit polon reference (no dense flags), also the hardware control when cells land on mixed GPU classes
[ "$C" != polon ] && argv+=(--lowrank_dense_ref --lowrank_dense_damping_ref "${DREF:-mean}" --lowrank_dense_damping "$C" --lowrank_dense_power "$P")
[ -n "$HALT_AFTER" ] && argv+=(--halt_after_step "$HALT_AFTER")
echo "DENSE_H2H_START $TAG lr=$LR c=$C p=$P host=$(hostname) job=${SLURM_JOB_ID:-local} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
rc=0
python -u train_lora.py "${argv[@]}" > "$OUT_DIR/$TAG.out" 2> "$OUT_DIR/$TAG.err" || rc=$?
n=$(grep -c '"event": "eval"' "$OUT_DIR/$TAG.out" || true)
nexp=$(( ${HALT_AFTER:-$MAX_STEPS} / EVAL_EVERY ))
last=$(grep '"event": "eval"' "$OUT_DIR/$TAG.out" | tail -1 | grep -o '"step": [0-9]*' | grep -o '[0-9]*' || true)
echo "DENSE_H2H_EXIT $TAG rc=$rc evals=$n (expect >= $nexp) last_eval_step=${last:-none}"
[ "$rc" = 0 ] && [ "$n" -ge "$nexp" ]
