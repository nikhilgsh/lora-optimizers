#!/bin/bash
# Drained floor on Llama-3.2-1B at shared S = 0.036 (sstar_rank_invariance.md eq. 3 check, R3 on Llama):
# the e12_frob_ema grid command (results/frob_ema/r<r>_S0.036.log) with 2500 steps and S dropped to 0.0036 after step 2000.
# Floor F = eval_loss(step 2000) - eval_loss(step 2500). Usage: llama_drain.sh <lora_r> [S, default 0.036]
# Resumable: checkpoints every 250 steps to ceph; a rerun resumes from the latest one (train.py removes the dir on a clean finish).
set -eo pipefail
r=$1; S=${2:-0.036}; tag=r$r; [ "$S" = 0.036 ] || tag=r${r}_S$S
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
cd /mnt/home/nghosh/lora
export WANDB_MODE=offline HF_HOME=/mnt/home/nghosh/ceph/hf_cache
CK=/mnt/ceph/users/nghosh/lora_ckpt/llama_drain/$tag; mkdir -p "$CK"
LOG=results/frob_drain/${tag}.log
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if grep -q '"step": 2500' "$LOG" 2>/dev/null && grep -q '"event": "eval"' "$LOG"; then
    echo "already complete"
else
    resume=()
    last=$( (ls -d "$CK"/ckpt_step* 2>/dev/null || true) | sed 's/.*ckpt_step//' | sort -n | tail -1)   # no checkpoint yet: empty
    [ -n "$last" ] && resume=(--resume_from "$CK/ckpt_step$last") && echo "resuming from step $last"
    python -u train_lora.py --model_name meta-llama/Llama-3.2-1B --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32 \
      --data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 --compile \
      --batch_size 4 --grad_accum_steps 4 --max_steps 2500 --eval_every 250 --lr 1e-2 --optimizer kl-diag-polar-lora --seed 0 \
      --lora_r $r --lora_alpha $r --beta1 0.9 --curvature_beta 0.99 --precond_refresh_every 10 --precond_delta 1e-4 \
      --polar_method polar_express --muon_ns_steps 8 --cw_picard_iters 1 --cw_nesterov --precond_method gram_ns --higham_iters 8 \
      --lr_scheduler_type constant --log_basic_diagnostics --optim_diagnostics_every 100 \
      --cw_step_schedule results/frob_step/sched_S${S}_drain500.json \
      --checkpoint_dir "$CK" --checkpoint_every 250 --checkpoint_keep_last 1 "${resume[@]}" \
      >> "$LOG" 2>> results/frob_drain/${tag}.err
fi
python - "$tag" <<'PY'
import json, sys
r = sys.argv[1]
ev = {e["step"]: e["eval_loss"] for e in map(json.loads, (l for l in open(f"results/frob_drain/{r}.log") if '"event": "eval"' in l))}
assert 2000 in ev and 2500 in ev, f"missing evals at 2000/2500: {sorted(ev)}"
print(f"LLAMA_DRAIN_OK {r}: L(2000) {ev[2000]:.5f}  L(2500) {ev[2500]:.5f}  floor {ev[2000] - ev[2500]:.5f}")
PY
