#!/bin/bash
# Generalisation of llama_omega_worker.sh to env S (shared step size, default 0.036; other S read from
# results/frob_step/r<r>_S<S>.log) and SEED (training seed, default 0). The checkpoint root gains an S<S> level.
# omega and m/N on the mean path at one step size S = 0.036 shared by all ranks, Llama-3.2-1B PoLoRA on
# OpenMathInstruct-2 (the results/frob_ema/r<r>_S0.036 runs; docs/notes/sstar_rank_invariance.md §5, §9).
# Those runs kept no optimizer state, so each rank is retrained with its recorded command and a checkpoint at the end.
# Roles (one per allocation):
#   cont        : retrain 0 -> 2000 with the recorded command (same flags, --cw_step_schedule holds S), keeping
#                 ckpt_step2000 (optimizer state) and the 0.99 weight average; eval at 1000 and 2000 to compare with
#                 the recorded eval loss.
#   accum <g,g> : GROUP_SIZE draws per listed group at the averaged weights + step-2000 optimizer state
#                 (lora_playground/assumption_ema.py accum); sums saved per group.
#   synbuf      : synthetic-momentum-buffer pass (assumption_ema.synbuf) on all NG groups ->
#                 results/assumption_tests/llama_S0.036/r<r>_ema_synbuf.json (omega, m/N, SNR_f, omega_gain).
# The checkpoint dir is deleted once the synbuf JSON exists. Args: rank role [groups]. Env: NG (8), GROUP_SIZE (128),
# NSYN (256), NT2 (24).
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
r=$1; role=$2; groups=${3:-}
NG=${NG:-8}; GROUP_SIZE=${GROUP_SIZE:-128}; NSYN=${NSYN:-256}; NT2=${NT2:-24}
S=${S:-0.036}; SEED=${SEED:-0}; SUF=$([ "$SEED" = 0 ] || echo _seed$SEED)
if [ "$S" = 0.036 ]; then SRC=results/frob_ema/r${r}_S0.036.log; else SRC=results/frob_step/r${r}_S$S.log; fi
O=results/assumption_tests/llama_S$S$SUF; C=/mnt/ceph/users/nghosh/lora_ckpt/e14_omega_llama/S$S$SUF/r$r
K=$C/ckpt_step2000; EMA=$C/ema_b0.99.safetensors; D=$C/groups
CMDLOG=$O/train_r${r}.cmdlog      # config event with the cleaned command; the probe runner reads its flags from it
OUT=$O/r${r}_ema_synbuf.json
mkdir -p $O $C
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ ! -f $CMDLOG ]; then
  python - "$SRC" "$CMDLOG" "$SEED" <<'EOF'
import json, shlex, sys
src, dst, seed = sys.argv[1:]
cmd = next(json.loads(l)["command"] for l in open(src) if '"event": "config"' in l)
t = [x for x in shlex.split(cmd) if not x.endswith("python")]
drop = {"--save_final_adapter": 1, "--save_ema_adapter": 1, "--weight_ema_betas": 1, "--eval_every": 1,
        "--checkpoint_dir": 1, "--checkpoint_every": 1, "--checkpoint_keep_last": 1, "--keep_checkpoints": 0}
out, i = [], 0
while i < len(t):
    if t[i] in drop:
        i += 1 + drop[t[i]]
        continue
    out.append(t[i]); i += 1
assert "--cw_step_schedule" in out and "--max_steps" in out
out[out.index("--seed") + 1] = seed      # SEED env: a second training run at the same flags
json.dump({"event": "config", "command": shlex.join(out), "source_log": src}, open(dst, "w")); open(dst, "a").write("\n")
EOF
fi
BASE=$(python -c "import json;print(json.loads(open('$CMDLOG').readline())['command'])")
if [ "$role" = cont ]; then
  if [ -d "$K" ] && [ -f "$EMA" ]; then echo "cont already done"; else
    python -u $BASE --eval_every 1000 --checkpoint_dir $C --checkpoint_every 2000 --checkpoint_keep_last 0 \
      --keep_checkpoints --weight_ema_betas 0.99 --save_ema_adapter $C/ema.safetensors > $O/cont_r$r.log 2> $O/cont_r$r.err
    echo "cont r$r exit $?"
    python - $SRC $O/cont_r$r.log <<'EOF'
import json, sys
ev = lambda f: {d["step"]: d["eval_loss"] for d in map(json.loads, (l for l in open(f) if '"event": "eval"' in l))}
a, b = ev(sys.argv[1]), ev(sys.argv[2])
for s in sorted(set(a) & set(b)):
    print(f"CONT_CHECK step {s}: recorded {a[s]:.4f} rerun {b[s]:.4f}")
EOF
  fi
  [ -d "$K" ] && [ -f "$EMA" ] && echo "LLAMA_OMEGA_CONT_OK r$r"
else
  [ -d "$K" ] || { echo "MISSING_CKPT $K"; exit 1; }
  [ -f "$EMA" ] || { echo "MISSING_EMA $EMA"; exit 1; }
  RUN="python -u scripts/diag/assumption_probe_run.py $CMDLOG $K $OUT 0 --accum 4 --horizon 2000 --ema $EMA"
  if [ "$role" = post ]; then   # all NG groups, then synbuf; children run with SLURM_JOB_ID cleared so their end-of-run cancel file does not cancel this allocation
    SLURM_JOB_ID= bash $0 $r accum $(seq -s, 0 $((NG - 1)))
    SLURM_JOB_ID= bash $0 $r synbuf
    exit 0
  elif [ "$role" = accum ]; then
    tag=r${r}_g${groups//,/-}
    /usr/bin/time -f "accum r$r groups $groups wall %e s" $RUN --assumption_ema_mode accum --assumption_ema_dir $D \
      --assumption_ema_groups $groups --assumption_ema_group_size $GROUP_SIZE > $O/accum_$tag.log 2> $O/accum_$tag.err
    echo "accum r$r groups $groups exit $?"; tail -1 $O/accum_$tag.err
    echo "LLAMA_OMEGA_GROUPS r$r: $(ls $D/group*.pt 2>/dev/null | wc -l) of $NG saved"
  elif [ "$role" = synbuf ]; then
    [ "$(ls $D/group*.pt 2>/dev/null | wc -l)" -ge "$NG" ] || { echo "GROUPS_INCOMPLETE r$r"; exit 1; }
    /usr/bin/time -f "synbuf r$r wall %e s" $RUN --assumption_ema_mode synbuf --assumption_ema_dir $D \
      --assumption_ema_synbuf_draws $NSYN --assumption_ema_t2 $NT2 --assumption_ema_out $OUT > $O/synbuf_r$r.log 2> $O/synbuf_r$r.err
    echo "synbuf r$r exit $?"; tail -1 $O/synbuf_r$r.err
    [ -f "$OUT" ] && echo "LLAMA_OMEGA_SYNBUF_OK r$r" && rm -rf "$C" && echo "deleted $C"
  fi
fi
[ -n "$SLURM_JOB_ID" ] && printf "# llama omega worker finished\njob: %s\n" "$SLURM_JOB_ID" > /mnt/home/nghosh/lora/slurm_cancel_pending/loms_done_$SLURM_JOB_ID.txt
exit 0
