#!/bin/bash
# Assumption tests of docs/notes/sstar_rank_invariance.md (lora_playground/assumption_probe.py) for one rank of the
# Qwen2.5-0.5B PoLoRA step-response runs (results/step_response/train_r<r>.log):
#   1. continue ckpt_step2000 at the same lr to step 2500 with a 0.99 weight EMA, saving the EMA adapter and a
#      checkpoint (optimizer state) at step 2500;
#   2. probe ckpt_step2500 with its own (iterate) weights and with the EMA adapter (same optimizer state);
#   3. delete the checkpoint dir once both JSONs exist.
# Args: rank [smoke]. smoke = continue 2000 -> 2021 (checkpoint at 2020, EMA saved at 2021), 6 draws, 2 T2 draws.
# Env LR: continue (and probe) at this learning rate instead of the source run's, e.g. to match S across ranks;
#   writes to a separate checkpoint dir and r<r>_lr<LR>_ema.json, and probes the EMA arm only.
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1
r=$1; mode=${2:-prod}
SUF=""; LRARGS=(); ARMS="iterate ema"
[ -n "${LR:-}" ] && { SUF="_lr$LR"; LRARGS=(--lr "$LR"); ARMS=ema; }
K0=/mnt/ceph/users/nghosh/lora_ckpt/e10_stepresp_qwen05/r$r/ckpt_step2000
if [ "$mode" = smoke ]; then
  O=results/assumption_tests/smoke; C=/mnt/ceph/users/nghosh/lora_ckpt/e12_assump_qwen05/smoke_r$r
  MAX=2021; EVERY=20; KS=2020; DRAWS=6; T2=2; HALF=1
else
  O=results/assumption_tests; C=/mnt/ceph/users/nghosh/lora_ckpt/e12_assump_qwen05/r$r$SUF
  MAX=2500; EVERY=500; KS=2500; DRAWS=64; T2=16; HALF=$([ "$r" = 16 ] && echo 4 || echo 0)
fi
mkdir -p $O $C
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
K=$C/ckpt_step$KS
EMA=$C/ema_b0.99.safetensors
if [ -f "$EMA" ] && [ -d "$K" ]; then
  echo "continuation already done: $K $EMA"
else
  CMD=$(python - "$r" "$K0" "$C" "$MAX" "$EVERY" "${LRARGS[@]}" <<'EOF'
import json, shlex, sys
r, k0, c, mx, every = sys.argv[1:6]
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
        "--weight_ema_betas", "0.99", "--save_ema_adapter", f"{c}/ema.safetensors"] + sys.argv[6:]   # --lr LR (argparse: last wins)
print(shlex.join(["train_lora.py"] + out))
EOF
)
  echo "continuation: python $CMD"
  python -u $CMD > $O/cont_r$r$SUF.log 2> $O/cont_r$r$SUF.err
  echo "continuation r$r exit $?"
fi
[ -d "$K" ] || { echo "MISSING_CKPT $K"; exit 1; }
[ -f "$EMA" ] || { echo "MISSING_EMA $EMA"; exit 1; }
for arm in $ARMS; do
  extra=""; [ $arm = ema ] && extra="--ema $EMA"
  out=$O/r${r}${SUF}_$arm.json
  [ -f "$out" ] && { echo "exists $out"; continue; }
  /usr/bin/time -f "probe r$r $arm wall %e s" python -u scripts/diag/assumption_probe_run.py results/step_response/train_r$r.log \
    $K $out $DRAWS --t2 $T2 --half $HALF --accum 4 --horizon 2000 $extra "${LRARGS[@]}" > $O/r${r}${SUF}_$arm.log 2> $O/r${r}${SUF}_$arm.err
  echo "probe r$r $arm exit $?"; tail -1 $O/r${r}${SUF}_$arm.err
done
if [ "$mode" = smoke ]; then
  python - $O/r${r}_iterate.json $O/r${r}_ema.json <<'EOF'
import json, math, sys
ok = True
for f in sys.argv[1:]:
    j = json.load(open(f)); s = j["summary"]
    print("==", f)
    for k, v in s.items():
        print(f"  {k} = {v}")
    num = {k: v for k, v in s.items() if isinstance(v, float)}
    bad = [k for k, v in num.items() if not math.isfinite(v) and k not in ("stein_N_over_N",)]
    checks = {"all scalar fields finite": not bad, "eps0_rel_diff < 1e-3": s["eps0_rel_diff"] < 1e-3,
              "gamma_zeta > 0": s["gamma_zeta"] > 0, "S > 0": s["S"] > 0,
              "per-matrix records": len(j["per_matrix"]) == 168,
              "eigs per side = r": all(len(p["A"]["eig_mean"]) == p["A"]["r"] for p in j["per_matrix"]),
              "linearity eps/2 within 20%": all(0.8 < v < 1.25 for v in s["linearity_half_over_full"].values() if v)}
    for c, v in checks.items():
        print(f"  check {c}: {'ok' if v else 'FAIL'}" + (f" {bad}" if c.startswith("all") and bad else ""))
        ok &= bool(v)
print("SMOKE PASS" if ok else "SMOKE FAIL")
EOF
fi
want=$(echo $ARMS | wc -w); n=0; for arm in $ARMS; do [ -f $O/r${r}${SUF}_$arm.json ] && n=$((n+1)); done
echo "ASSUMPTION r$r$SUF: $n of $want JSONs written"
[ "$n" -eq "$want" ] && rm -rf "$C" && echo "deleted $C"
[ -n "$SLURM_JOB_ID" ] && printf "# assumption-probe worker finished\njob: %s\n" "$SLURM_JOB_ID" > /mnt/home/nghosh/lora/slurm_cancel_pending/asm_done_$SLURM_JOB_ID.txt
exit 0
