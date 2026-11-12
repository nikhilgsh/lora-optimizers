#!/bin/bash
# Smoke of the assumption_ema pipeline on r16 (local GPU): kernel check, accumulation split across "jobs", merge check
# against a single job and against a repeat of the single job (GPU run-to-run nondeterminism), T2 on 3 groups,
# the iterate arm (analyse), then prints every summary field and a verdict line.
# Needs the smoke continuation (scripts/diag/assumption_ema_worker.sh with SMOKE=1 ... cont) already done.
cd /mnt/home/nghosh/lora
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1
C=/mnt/ceph/users/nghosh/lora_ckpt/e12_assump_qwen05/smoke_ema_r16; O=results/assumption_tests/smoke_ema
K=$C/ckpt_step2020; EMA=$C/ema_b0.99.safetensors
RUN="python -u scripts/diag/assumption_probe_run.py results/step_response/train_r16.log $K /dev/null 0 --accum 4 --horizon 2000 --ema $EMA"
rm -rf $C/groups $C/groups_split $C/groups_rep $C/groups_iter $C/t2.lock $O/r16_ema2048.json $O/r16_iterate256.json
$RUN --assumption_ema_mode check --assumption_ema_seed_base 777 > $O/check.log 2> $O/check.err; echo "check exit $?"
grep KERNEL_CHECK $O/check.log
SMOKE=1 NG=3 GROUP_SIZE=3 NT2=2 bash scripts/diag/assumption_ema_worker.sh 16 0,1 > $O/w01.out 2>&1; echo "w01 done"
for g in 0 1; do $RUN --assumption_ema_mode accum --assumption_ema_dir $C/groups_split --assumption_ema_groups $g \
  --assumption_ema_group_size 3 > $O/split_g$g.log 2> $O/split_g$g.err; echo "split g$g exit $?"; done
$RUN --assumption_ema_mode accum --assumption_ema_dir $C/groups_rep --assumption_ema_groups 0,1 \
  --assumption_ema_group_size 3 > $O/rep.log 2> $O/rep.err; echo "rep exit $?"
SMOKE=1 NG=3 GROUP_SIZE=3 NT2=2 bash scripts/diag/assumption_ema_worker.sh 16 2 > $O/w2.out 2>&1; cat $O/w2.out
SMOKE=1 ITER_DRAWS=4 bash scripts/diag/assumption_ema_worker.sh 16 0 iter > $O/witer.out 2>&1; cat $O/witer.out
echo "== split vs single"; python scripts/diag/assumption_ema_split_check.py $C/groups $C/groups_split | grep -v "merged .*_median"
echo "== repeat vs single (run-to-run baseline)"; python scripts/diag/assumption_ema_split_check.py $C/groups $C/groups_rep | grep -v "merged .*_median"
python - $O/r16_ema2048.json $O/r16_iterate256.json <<'EOF'
import json, math, sys
ok = True
for f in sys.argv[1:]:
    s = json.load(open(f))["summary"]
    print("==", f)
    for k, v in s.items():
        print(f"  {k} = {v}")
    need = ["snr_f", "snr_f_formula", "uptake_mean_wmedian", "uptake_noise_wmedian", "omega_C_global",
            "omega_C_per_matrix", "Z_cv_global", "check_x_vs_sBtG_rel_max", "m_over_N", "STm",
            "stable_rank_mean_A_summed", "spike_over_noise_B_summed"]
    if "ema2048" in f:
        need += ["omega", "omega_corrected", "omega_corrected_se", "stein_N_over_N", "eps0_rel_diff"]
    miss = [k for k in need if k not in s or not isinstance(s[k], float) or not math.isfinite(s[k])]
    checks = {"required fields present+finite": not miss,
              "x = s B^T G (rel < 2e-2)": s["check_x_vs_sBtG_rel_max"] < 2e-2,
              "<G,J(g)> = ||x||^2 (within 2%)": all(abs(v - 1) < 0.02 for v in s["check_identity_GJ_over_x2"])}
    if "ema2048" in f:
        checks["eps0 < 1e-3"] = s["eps0_rel_diff"] < 1e-3
        checks["linearity eps/2 within 1%"] = abs(s["linearity_half_over_full"] - 1) < 0.01
    for c, v in checks.items():
        print(f"  check {c}: {'ok' if v else 'FAIL'}" + (f" missing {miss}" if c.startswith("required") and miss else ""))
        ok &= bool(v)
print("SMOKE PASS" if ok else "SMOKE FAIL")
EOF
