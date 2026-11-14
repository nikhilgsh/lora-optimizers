#!/bin/bash
# Unit counts (d_mu, d_sigma, q) and omega, m/N at training length T, at the shared S = 0.036 (Llama-3.2-1B PoLoRA on
# OpenMathInstruct-2; docs/notes/sstar_rank_invariance.md §9, §11). The T = 2000 version is llama_omega_worker.sh;
# this one parametrizes the length so the terms of (17) can be compared at T = 1000, 2000 and 4000.
# Roles (one per allocation):
#   cont : train 0 -> T with the recorded command of rank r, checkpoints every 500 steps (resumes from the latest after
#          a wall-time kill), keeping ckpt_step<T> (optimizer state) and the 0.99 weight average. If the run was resumed,
#          the weight average restarts at the resume step (window ~100 steps), which matters only near the end.
#   post : NG groups of GROUP_SIZE draws at the averaged weights + step-T optimizer state (assumption_ema accum), the
#          synthetic-buffer pass (omega, m/N, SNR_f), and unit_counts.py on the groups. The checkpoints are deleted
#          once both JSONs exist; the groups are kept.
# Args: rank T role. Env: NG (8), GROUP_SIZE (128), NSYN (256), NT2 (24).
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
r=$1; T=$2; role=$3
NG=${NG:-8}; GROUP_SIZE=${GROUP_SIZE:-128}; NSYN=${NSYN:-256}; NT2=${NT2:-24}
O=results/assumption_tests/llama_S0.036/tscan; C=/mnt/ceph/users/nghosh/lora_ckpt/e16_omega_T/r${r}_T$T
K=$C/ckpt_step$T; EMA=$C/ema_b0.99.safetensors; D=$C/groups
CMDLOG=$O/train_r${r}_T$T.cmdlog
OUT=$O/r${r}_T${T}_ema_synbuf.json; UC=$O/unit_counts_r${r}_T$T.json
mkdir -p $O $C
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ ! -f $CMDLOG ]; then   # the T=2000 cleaned command with --max_steps T
  python - results/assumption_tests/llama_S0.036/train_r${r}.cmdlog $CMDLOG $T <<'EOF'
import json, sys
src, dst, T = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.loads(open(src).readline())
assert "--max_steps 2000" in d["command"]
d["command"] = d["command"].replace("--max_steps 2000", f"--max_steps {T}")
open(dst, "w").write(json.dumps(d) + "\n")
EOF
fi
BASE=$(python -c "import json;print(json.loads(open('$CMDLOG').readline())['command'])")
if [ "$role" = cont ]; then
  if [ -d "$K" ] && [ -f "$EMA" ]; then echo "cont already done"; else
    N=$(ls -d $C/ckpt_step* 2>/dev/null | sed 's/.*ckpt_step//' | sort -n | tail -1)
    RES=""; [ -n "$N" ] && RES="--resume_from $C/ckpt_step$N" && echo "resuming from step $N"
    python -u $BASE --eval_every 1000 --checkpoint_dir $C --checkpoint_every 500 --checkpoint_keep_last 0 \
      --keep_checkpoints --weight_ema_betas 0.99 --save_ema_adapter $C/ema.safetensors $RES \
      >> $O/cont_r${r}_T$T.log 2>> $O/cont_r${r}_T$T.err
    echo "cont r$r T$T exit $?"
    for s in $(ls -d $C/ckpt_step* 2>/dev/null | sed 's/.*ckpt_step//'); do [ "$s" = "$T" ] || rm -rf $C/ckpt_step$s; done
  fi
  [ -d "$K" ] && [ -f "$EMA" ] && echo "OMEGA_T_CONT_OK r$r T$T"
elif [ "$role" = post ]; then
  [ -d "$K" ] || { echo "MISSING_CKPT $K"; exit 1; }
  [ -f "$EMA" ] || { echo "MISSING_EMA $EMA"; exit 1; }
  RUN="python -u scripts/diag/assumption_probe_run.py $CMDLOG $K $OUT 0 --accum 4 --horizon $T --ema $EMA"
  if [ -n "$ACC_GROUPS" ]; then   # parallel split: only these groups, then stop (a later full post does synbuf)
    $RUN --assumption_ema_mode accum --assumption_ema_dir $D --assumption_ema_groups $ACC_GROUPS \
      --assumption_ema_group_size $GROUP_SIZE > $O/accum_r${r}_T${T}_g${ACC_GROUPS//,/-}.log 2> $O/accum_r${r}_T${T}_g${ACC_GROUPS//,/-}.err
    echo "accum r$r T$T groups $ACC_GROUPS exit $?; $(ls $D/group*.pt 2>/dev/null | wc -l) of $NG groups"
    exit 0
  fi
  if [ "$(ls $D/group*.pt 2>/dev/null | wc -l)" -lt "$NG" ]; then
    $RUN --assumption_ema_mode accum --assumption_ema_dir $D --assumption_ema_groups $(seq -s, 0 $((NG - 1))) \
      --assumption_ema_group_size $GROUP_SIZE > $O/accum_r${r}_T$T.log 2> $O/accum_r${r}_T$T.err
    echo "accum r$r T$T exit $?; $(ls $D/group*.pt 2>/dev/null | wc -l) of $NG groups"
  fi
  [ -f "$OUT" ] || $RUN --assumption_ema_mode synbuf --assumption_ema_dir $D --assumption_ema_synbuf_draws $NSYN \
    --assumption_ema_t2 $NT2 --assumption_ema_out $OUT > $O/synbuf_r${r}_T$T.log 2> $O/synbuf_r${r}_T$T.err
  [ -f "$UC" ] || python -u scripts/analysis/unit_counts.py --groups $D --out $UC > $O/unit_counts_r${r}_T$T.log 2>&1
  [ -f "$OUT" ] && [ -f "$UC" ] && echo "OMEGA_T_POST_OK r$r T$T" && rm -rf $C/ckpt_step*
fi
exit 0
