#!/bin/bash
# 20000-step PoLoRA run at a fixed merged step size S (Llama-3.2-1B / OpenMathInstruct-2), instrumented for
# docs/notes/sstar_rank_invariance.md: the recorded S=0.036 command of results/assumption_tests/llama_S0.036/train_r<r>.cmdlog
# with --max_steps 20000, the S schedule swapped for sched_S<S>.json, eval + weight-EMA eval every 500 steps,
# resume checkpoints every 500 (last 2 kept), full resume checkpoints at 4000/9000/15000/20000 copied to
# ceph (for gradient probes), and every 500-step adapter copied to ceph before pruning. Resumes from the latest checkpoint on restart. Args: rank S [T].
# Smoke overrides (env): CKPT_EVERY (500), MILESTONES (4000|9000|15000|20000 as a space list), TAG (output suffix).
set -o pipefail
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1
r=$1; S=$2; T=${3:-20000}; CE=${CKPT_EVERY:-500}; MS=${MILESTONES:-4000 9000 15000 20000}; NEED=$((T / CE))
O=results/assumption_tests/long_run; C=/mnt/ceph/users/nghosh/lora_ckpt/e17_long/r${r}_S$S$TAG; mkdir -p $O $C/adapters $C/milestones
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# claim guard for duplicate routes (same run queued on two GPU classes): the first copy to start owns the run;
# a later copy exits 75 while the owner's job is still alive (stale claims from dead jobs are taken over).
if ! mkdir $C/claim 2>/dev/null; then
  OWN=$(cat $C/claim/job 2>/dev/null)
  if [ -n "$OWN" ] && [ "$OWN" != "$SLURM_JOB_ID" ] && squeue -h -j "$OWN" -t R 2>/dev/null | grep -q .; then
    echo "run r$r S$S owned by running job $OWN; exiting"; exit 75
  fi
fi
echo "${SLURM_JOB_ID:-local}" > $C/claim/job
BASE=$(python -c "import json;print(json.loads(open('results/assumption_tests/llama_S0.036/train_r$r.cmdlog').readline())['command'])")
BASE=$(echo "$BASE" | sed "s/--max_steps 2000/--max_steps $T/; s|sched_S0.036.json|sched_S$S.json|")
echo "$BASE" | grep -q "max_steps $T" && echo "$BASE" | grep -q "sched_S$S.json" || { echo "COMMAND_REWRITE_FAILED: $BASE"; exit 1; }
K=$C/ckpt
N=$(ls -d $K/ckpt_step* 2>/dev/null | sed 's/.*ckpt_step//' | sort -n | tail -1)
RES=""; [ -n "$N" ] && RES="--resume_from $K/ckpt_step$N" && echo "resuming from step $N"
# adapter copier: every finished checkpoint's adapter folder -> $C/adapters/step<N> (before keep_last pruning)
( while true; do
    for k in $K/ckpt_step*; do
      [ -d "$k/adapter" ] && [ -f "$k/_COMPLETE.json" ] || continue
      s=${k##*ckpt_step}; [ -d $C/adapters/step$s ] || cp -r $k/adapter $C/adapters/step$s
      for m in $MS; do [ "$s" = "$m" ] && { [ -d $C/milestones/ckpt_step$s ] || cp -r $k $C/milestones/ckpt_step$s; }; done
    done
    [ -f $C/DONE ] && break; sleep 60
  done ) &
COPIER=$!
python -u $BASE --eval_every $CE --weight_ema_betas 0.99,0.995,0.998 --save_ema_adapter $C/ema.safetensors \
  --checkpoint_dir $K --checkpoint_every $CE --checkpoint_keep_last 2 --keep_checkpoints \
  $RES \
  >> $O/train_r${r}_S$S$TAG.log 2>> $O/train_r${r}_S$S$TAG.err
rc=$?
sleep 70; touch $C/DONE; wait $COPIER
[ $rc -eq 0 ] && [ -d $C/milestones/ckpt_step$T ] && rm -rf $K   # end-of-run checkpoints are in milestones/
n=$(ls -d $C/adapters/step* 2>/dev/null | wc -l)
echo "long run r$r S$S exit $rc, adapters saved: $n of $NEED"
[ $rc -eq 0 ] && [ $n -ge $NEED ] || exit 1
