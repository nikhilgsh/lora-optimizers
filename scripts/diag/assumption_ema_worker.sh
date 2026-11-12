#!/bin/bash
# Assumption tests with a resolved mean gradient (lora_playground/assumption_ema.py), Qwen2.5-0.5B PoLoRA, one rank,
# one share of the work. Several jobs per rank run in parallel:
#   cont  : (role cont, first job only) continue ckpt_step2000 to step 2500 at the same lr with a 0.99 weight EMA,
#           saving the EMA adapter and ckpt_step2500 (same continuation as scripts/diag/assumption_worker.sh), then
#           accumulate its groups;
#   accum : GROUP_SIZE draws per listed group at the EMA weights + step-2500 optimizer state; sums saved per group;
#   t2    : whichever accum job finds all NG groups saved (and wins the lock) merges them, runs T2 and writes
#           results/assumption_tests/r<r>_ema2048.json;
#   iter  : (role iter) the iterate arm: one group of ITER_DRAWS draws at the step-2500 iterate weights (no EMA),
#           merged and analysed without T2 -> results/assumption_tests/r<r>_iterate256.json.
#   synbuf_iter / synbuf_ema : synthetic-momentum-buffer pass (assumption_ema.synbuf) on the saved iterate / EMA
#           groups -> r<r>_iterate_synbuf.json / r<r>_ema2048_synbuf.json.
# The checkpoint dir (with all group sums) is deleted by whichever job finds all four JSONs written.
# Args: rank groups(comma) [role: cont, iter, cont,iter, synbuf_iter, synbuf_ema]. Env also NSYN (256). Env: NG (8), GROUP_SIZE (256), NT2 (24), ITER_DRAWS (256),
#       SMOKE=1 (tiny counts, separate dirs, nothing deleted).
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
r=$1; groups=$2; role=${3:-}
NG=${NG:-8}; GROUP_SIZE=${GROUP_SIZE:-256}; NT2=${NT2:-24}; ITER_DRAWS=${ITER_DRAWS:-256}
K0=/mnt/ceph/users/nghosh/lora_ckpt/e10_stepresp_qwen05/r$r/ckpt_step2000
if [ "${SMOKE:-0}" = 1 ]; then
  O=results/assumption_tests/smoke_ema; C=/mnt/ceph/users/nghosh/lora_ckpt/e12_assump_qwen05/smoke_ema_r$r
  MAX=2021; EVERY=20; KS=2020
else
  O=results/assumption_tests; C=/mnt/ceph/users/nghosh/lora_ckpt/e12_assump_qwen05/r$r
  MAX=2500; EVERY=500; KS=2500
fi
OUT=$O/r${r}_ema2048.json
OUTI=$O/r${r}_iterate256.json
D=$C/groups
K=$C/ckpt_step$KS
EMA=$C/ema_b0.99.safetensors
mkdir -p $O $C
tag=r${r}_g${groups//,/-}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [[ ",$role," == *,cont,* ]] && ! { [ -f "$EMA" ] && [ -d "$K" ]; }; then
  CMD=$(python - "$r" "$K0" "$C" "$MAX" "$EVERY" <<'EOF'
import json, shlex, sys
r, k0, c, mx, every = sys.argv[1:]
cmd = next(json.loads(l)["command"] for l in open(f"results/step_response/train_r{r}.log") if '"event": "config"' in l)
t = [x for x in shlex.split(cmd) if not x.endswith(("python", "train_lora.py"))]
drop = {"--max_steps": 1, "--checkpoint_dir": 1, "--checkpoint_every": 1, "--checkpoint_keep_last": 1, "--eval_every": 1,
        "--optim_diagnostics_every": 1, "--compile": 0, "--log_basic_diagnostics": 0, "--keep_checkpoints": 0}
out, i = [], 0
while i < len(t):
    if t[i] in drop:
        i += 1 + drop[t[i]]
        continue
    out.append(t[i]); i += 1
out += ["--max_steps", mx, "--eval_every", "100000", "--resume_from", k0, "--checkpoint_dir", c,
        "--checkpoint_every", every, "--checkpoint_keep_last", "0", "--keep_checkpoints", "--no-log_basic_diagnostics",
        "--resume_override_lr",   # same lr (kept from the log); the flag only permits the new checkpoint dir
        "--weight_ema_betas", "0.99", "--save_ema_adapter", f"{c}/ema.safetensors"]
print(shlex.join(["train_lora.py"] + out))
EOF
)
  echo "continuation: python $CMD"
  python -u $CMD > $O/ema2048_cont_r$r.log 2> $O/ema2048_cont_r$r.err
  echo "continuation r$r exit $?"
fi
[ -d "$K" ] || { echo "MISSING_CKPT $K"; exit 1; }
[ -f "$EMA" ] || { echo "MISSING_EMA $EMA"; exit 1; }
RUN0="python -u scripts/diag/assumption_probe_run.py results/step_response/train_r$r.log $K"
OUTSI=$O/r${r}_iterate_synbuf.json
OUTSE=$O/r${r}_ema2048_synbuf.json
NSYN=${NSYN:-256}
if [[ ",$role," == *,iter,* ]]; then
  if [ ! -f "$OUTI" ]; then
    /usr/bin/time -f "iter r$r wall %e s" $RUN0 $OUTI 0 --accum 4 --horizon 2000 --assumption_ema_mode accum \
      --assumption_ema_dir $C/groups_iter --assumption_ema_groups 0 --assumption_ema_group_size $ITER_DRAWS \
      --assumption_ema_seed_base 5000 > $O/iter256_accum_r$r.log 2> $O/iter256_accum_r$r.err
    echo "iter accum r$r exit $?"; tail -1 $O/iter256_accum_r$r.err
    $RUN0 $OUTI 0 --accum 4 --horizon 2000 --assumption_ema_mode analyse --assumption_ema_dir $C/groups_iter \
      --assumption_ema_out $OUTI > $O/iter256_analyse_r$r.log 2> $O/iter256_analyse_r$r.err
    echo "iter analyse r$r exit $?"; tail -1 $O/iter256_analyse_r$r.err
  fi
  [ -f "$OUTI" ] && echo "ASSUMPTION_ITER256 r$r: written $OUTI"
elif [[ "$role" == synbuf_iter || "$role" == synbuf_ema ]]; then
  if [ $role = synbuf_iter ]; then SO=$OUTSI; SD=$C/groups_iter; SE=""; else SO=$OUTSE; SD=$D; SE="--ema $EMA"; fi
  if [ ! -f "$SO" ]; then
    /usr/bin/time -f "$role r$r wall %e s" $RUN0 $SO 0 --accum 4 --horizon 2000 $SE --assumption_ema_mode synbuf \
      --assumption_ema_dir $SD --assumption_ema_synbuf_draws $NSYN --assumption_ema_t2 $NT2 --assumption_ema_out $SO \
      > $O/${role}_r$r.log 2> $O/${role}_r$r.err
    echo "$role r$r exit $?"; tail -1 $O/${role}_r$r.err
  fi
  [ -f "$SO" ] && echo "ASSUMPTION_SYNBUF r$r $role: written $SO"
else
  RUN="$RUN0 $OUT 0 --accum 4 --horizon 2000 --ema $EMA"
  /usr/bin/time -f "accum r$r groups $groups wall %e s" $RUN --assumption_ema_mode accum --assumption_ema_dir $D \
    --assumption_ema_groups $groups --assumption_ema_group_size $GROUP_SIZE > $O/ema2048_accum_$tag.log 2> $O/ema2048_accum_$tag.err
  echo "accum r$r groups $groups exit $?"; tail -1 $O/ema2048_accum_$tag.err
  ng=$(ls $D/group*.pt 2>/dev/null | wc -l)
  echo "r$r: $ng of $NG groups saved"
  if [ "$ng" -ge "$NG" ] && [ ! -f "$OUT" ] && mkdir $C/t2.lock 2>/dev/null; then
    /usr/bin/time -f "t2 r$r wall %e s" $RUN --assumption_ema_mode t2 --assumption_ema_dir $D --assumption_ema_t2 $NT2 \
      --assumption_ema_out $OUT > $O/ema2048_t2_r$r.log 2> $O/ema2048_t2_r$r.err
    echo "t2 r$r exit $?"; tail -1 $O/ema2048_t2_r$r.err
    if [ -f "$OUT" ]; then echo "ASSUMPTION_EMA2048 r$r: written $OUT"; else echo "ASSUMPTION_EMA2048 r$r: T2 FAILED"; rmdir $C/t2.lock; fi
  fi
fi
if [ -f "$OUT" ] && [ -f "$OUTI" ] && [ -f "$OUTSI" ] && [ -f "$OUTSE" ] && [ "${SMOKE:-0}" != 1 ]; then
  rm -rf "$C" && echo "deleted $C"
fi
[ -n "$SLURM_JOB_ID" ] && printf "# assumption ema2048/iter256/synbuf worker finished\njob: %s\n" "$SLURM_JOB_ID" > /mnt/home/nghosh/lora/slurm_cancel_pending/asm2_done_$SLURM_JOB_ID.txt
exit 0
