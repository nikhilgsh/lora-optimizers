"""Tables for results/sigma_curvature/wsd_trajectory_summary.txt from the outputs of the WSD-B128 trajectory pass:
sigma_curvature.py part 1 + part 4 per kept checkpoint (<root>/task_k/), llm_persist.py (<root>/persist_task*.json),
bnoise_llm.py (<root>/bnoise.jsonl).

    PYTHONPATH=scripts/diag python scripts/diag/wsd_trajectory_summary.py results/sigma_curvature/wsd_b128 results/sigma_curvature/wsd_trajectory_summary.txt
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

from sigma_curvature import pp_fit, per_matrix      # run with PYTHONPATH=scripts/diag (as sigma_curvature itself)

TB = 128                                            # training batch, sequences per optimizer step
RUN_LOGS = "logs/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/run_info/logs"
NYS_LOGS = "logs/lowrank_llama32_openmath_r256_9k_k2048_ref200_compact/run_info/logs"


def q(x):
    x = np.asarray(x, float)
    return f"{np.median(x):+.3f} [{np.quantile(x, .25):+.3f}, {np.quantile(x, .75):+.3f}]"


def table1(root, task):
    d = os.path.join(root, f"task_{task}")
    meta = json.load(open(os.path.join(d, "llm_meta.json")))
    rows = sorted(meta["ckpts"].items(), key=lambda kv: kv[1]["step"])
    lr = rows[0][1]["command"].split("--lr ")[1].split()[0]
    L = [f"--- task_{task} (lr {lr}); cells: median [q25, q75] over {len(meta['names'])} matrices",
         f"{'step':>5s} {'ctxCE':>8s} | {'ρ(σ,h^GN)':>26s} | {'ρ(σ,h^KFAC)':>26s} | {'frac ρGN>0':>10s} | "
         f"{'γA':>6s} {'pA':>6s} {'sA':>6s} | {'γB':>6s} {'pB':>6s} {'sB':>6s} | {'sign(sA+sB)=sign ρ':>18s}"]
    out = {}
    for lb, ck in rows:
        z = np.load(os.path.join(d, f"llm_{lb}_step{ck['step']}.npz"))
        n = z["sigma"].shape[0]
        rgn = np.array([per_matrix(z["sigma"][i], z["gn_sampled"][i])["rho"] for i in range(n)])
        rkf = np.array([per_matrix(z["sigma"][i], z["kfac_sampled"][i])["rho"] for i in range(n)])
        p4 = np.load(os.path.join(d, f"p4_{lb}_step{ck['step']}.npz"))
        fits = {s: [pp_fit(p4[f"{i}/lam_{s}"], p4[f"{i}/g_{s}"], p4[f"{i}/d_{s}"]) for i in range(n)] for s in "AB"}
        med = lambda s, k: np.median([f[k] for f in fits[s]])
        sab = np.array([fits["A"][i]["gm2p"] + fits["B"][i]["gm2p"] for i in range(n)])
        agree = np.mean(np.sign(sab) == np.sign(rgn))
        L.append(f"{ck['step']:5d} {ck['ctx_loss_true']:8.5f} | {q(rgn):>26s} | {q(rkf):>26s} | {np.mean(rgn > 0):10.2f} | "
                 f"{med('A', 'gamma'):+6.2f} {med('A', 'p'):+6.2f} {med('A', 'gm2p'):+6.2f} | {med('B', 'gamma'):+6.2f} "
                 f"{med('B', 'p'):+6.2f} {med('B', 'gm2p'):+6.2f} | {agree:18.2f}")
        out[ck["step"]] = dict(rho_gn=float(np.median(rgn)), rho_kfac=float(np.median(rkf)))
    return L, out


def table2(root, task, suffix=""):
    f = os.path.join(root, f"persist_task{task}{suffix}.json")
    if not os.path.exists(f):
        return [f"(missing {f})"]
    rec = json.load(open(f))
    san = rec["sanity"].get("A0_norm_vs_A112_disp", {})
    L = [f"--- task_{task}, X_0 = {rec['origin']}" + (
        "; |A_0| / |A_112 - A_0| per module: " + ", ".join(f"{v[0]:.2f}/{v[1]:.2f}" for v in san.values()) if san else "")]
    for ref, R in rec["refs"].items():
        steps = [r["step"] for r in next(iter(R.values()))]
        L.append(f"  basis at step {ref}; cells: median over the 8 (module, side) [min, max]; agree = #(sign s_N = sign ρ)")
        L.append(f"  {'t':>5s} {'n':>5s} | {'s_E':>20s} | {'s_π':>20s} | {'s_N':>20s} | {'ρπλ':>6s} | {'#s_π<0':>6s} | "
                 f"{'agree A':>7s} {'agree B':>7s} | {'max π':>6s} {'max|resid|':>10s}")
        for j, t in enumerate(steps):
            rs = {k: rows[j] for k, rows in R.items()}
            c = lambda f: (lambda v: f"{np.median(v):+.2f} [{min(v):+.2f}, {max(v):+.2f}]")([r[f] for r in rs.values()])
            ag = {sd: sum(np.sign(r["s_N"]) == np.sign(r["rho"]) for k, r in rs.items()
                          if k.endswith(sd) and r["rho"] is not None) for sd in "AB"}
            L.append(f"  {t:5d} {rs[next(iter(rs))]['n']:5d} | {c('s_E'):>20s} | {c('s_pi'):>20s} | {c('s_N'):>20s} | "
                     f"{np.median([r['rho_pi_lam'] for r in rs.values()]):+6.2f} | "
                     f"{sum(r['s_pi'] < 0 for r in rs.values()):4d}/8 | {ag['A']:5d}/4 {ag['B']:5d}/4 | "
                     f"{max(r['pi_max'] for r in rs.values()):6.3f} {max(abs(r['resid']) for r in rs.values()):10.0e}")
        L.append("  per module: s_N (side A, side B) and ρ(σ,h^GN) at each window end")
        for m in sorted({k.rsplit("/", 1)[0] for k in R}):
            L.append(f"    {m.replace('layers.', 'L').replace('self_attn.', ''):10s} " + " | ".join(
                f"{t}: {R[m + '/A'][j]['s_N']:+.2f} {R[m + '/B'][j]['s_N']:+.2f} ρ " + (
                    f"{R[m + '/A'][j]['rho']:+.2f}" if R[m + '/A'][j]["rho"] is not None else "na")
                for j, t in enumerate(steps)))
    return L


def table3(root):
    f = os.path.join(root, "bnoise.jsonl")
    if not os.path.exists(f):
        return ["(missing bnoise.jsonl)"]
    recs = [json.loads(x) for x in open(f)]
    recs.sort(key=lambda r: int(r["tag"].rsplit("_s", 1)[1]))
    L = [f"{'step':>5s} {'f=t/T':>6s} | {'draw loss':>9s} | {'B_noise all':>16s} | {'A side':>16s} | {'B side':>16s} | "
         f"{'SNR=128/B_noise':>15s} | {'SNR/SNR(f≈0.1)':>14s}"]
    base = None
    for r in recs:
        s = int(r["tag"].rsplit("_s", 1)[1])
        p = r["parts"]
        snr = TB / p["all"]["B_noise"]
        if s == 112:
            base = snr
        L.append(f"{s:5d} {s / 1125:6.3f} | {r['mean_draw_loss']:9.4f} | {p['all']['B_noise']:8.1f} ± {p['all']['B_noise_se']:5.1f} | "
                 f"{p['sideA']['B_noise']:8.1f} ± {p['sideA']['B_noise_se']:5.1f} | {p['sideB']['B_noise']:8.1f} ± "
                 f"{p['sideB']['B_noise_se']:5.1f} | {snr:15.3f} | " + (f"{snr / base:14.2f}" if base else ""))
    return L


def main(root, out):
    L = ["# WSD B128 trajectory: mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128 (kl-lowrank-polar-lora, "
         "merged Frobenius rule, one-sided / identity r side, Llama-3.2-1B OpenMath r256, 1125 steps, lr held to 50% "
         "then linear to 0)",
         "# producers: scripts/diag/sigma_curvature.py (part 1 + part 4, --dense_save_pairs), scripts/diag/llm_persist.py,"
         " scripts/diag/bnoise_llm.py; tables: scripts/diag/wsd_trajectory_summary.py; raw outputs in " + root, ""]
    sm = json.load(open(os.path.join(root, "sanity_nys9000", "llm_meta.json")))["ckpts"]["nystrom_k2048_b16_s9000"]
    z = np.load(os.path.join(root, "sanity_nys9000", f"llm_nystrom_k2048_b16_s9000_step{sm['step']}.npz"))
    rho_new = [per_matrix(z["sigma"][i], z["gn_sampled"][i])["rho"] for i in range(z["sigma"].shape[0])]
    old = json.load(open("results/sigma_curvature/llm_summary.json"))["nystrom_k2048_b16_s9000"]["stats"]["GN/rho"]
    L += ["## SANITY",
          f"re-run of part 1 on nystrom_k2048_b16_s9000: ρ(σ,h^GN) median {q(rho_new)} vs recorded "
          f"{old['median']:+.3f} [{old['q25']:+.3f}, {old['q75']:+.3f}] (results/sigma_curvature/llm_summary.json); "
          f"context CE {sm['ctx_loss_true']:.5f}"]
    for t in sorted(int(x.split("task_")[1]) for x in glob.glob(os.path.join(root, "task_*"))):
        mp = os.path.join(root, f"task_{t}", "llm_meta.json")
        if os.path.exists(mp):
            ck = max(json.load(open(mp))["ckpts"].values(), key=lambda c: c["step"])
            ev = None
            log = os.path.join(RUN_LOGS, f"log_{t}.out")
            if os.path.exists(log):
                evs = [json.loads(x) for x in open(log) if x.startswith("{") and '"event": "eval"' in x]
                cfg = [x for x in open(log) if '"event": "config"' in x]
                assert not cfg or f"task_{t}" in cfg[0], (log, "task mismatch")
                ev = evs[-1] if evs else None
            L.append(f"task_{t} step {ck['step']}: 16-context CE {ck['ctx_loss_true']:.5f}; logged eval (full eval split) "
                     + (f"step {ev['step']} {ev['eval_loss']:.5f}, offset {ck['ctx_loss_true'] - ev['eval_loss']:+.4f}"
                        if ev else "n/a"))
    nl = os.path.join(NYS_LOGS, "log_0.out")
    nev = [json.loads(x) for x in open(nl) if x.startswith("{") and '"event": "eval"' in x][-1]
    L.append(f"reference offset on nystrom_k2048_b16_s9000: 16-context CE {sm['ctx_loss_true']:.5f} - logged step "
             f"{nev['step']} {nev['eval_loss']:.5f} = {sm['ctx_loss_true'] - nev['eval_loss']:+.4f}")
    L += [""]
    L += ["## Q1. σ vs curvature over training (sigma_curvature.py part 1 and part 4, same 16 eval contexts)",
          "ρ(σ,h) = Spearman over the 256 singular directions u_i v_iᵀ of W = sBA between σ_i and h_i (h^GN: sampled-label "
          "Gauss-Newton; h^KFAC: its K-FAC factorisation); ctxCE = true-label CE on the 16 contexts.",
          "Part 4 per side: γ = slope of log g_j (held-out gradient energy) on log λ_j; p from log(d_j/g_j) = -2p log λ_j; "
          "s = γ-2p = slope of log step energy d_j on log λ_j; medians over 112 matrices; last column: fraction of "
          "matrices with sign(s_A+s_B) = sign ρ(σ,h^GN)."]
    for t in sorted(int(x.split("task_")[1]) for x in glob.glob(os.path.join(root, "task_*"))):
        if os.path.exists(os.path.join(root, f"task_{t}", "llm_meta.json")):
            L += table1(root, t)[0]
    L += ["", "## Q2. persistence of factor steps along dense K-FAC eigvecs (llm_persist.py; definitions = "
          "lora_teacher_ce_sigma_curv.summary_persist)",
          "window [X_0 step, t] cumulative; E_j = Σ_steps ||Δ v_j||², N_j = ||(X_t - X_0) v_j||², π_j = N_j/(n E_j); "
          "s_E, s_π, s_N = OLS slopes of log E, log π, log N on log λ_j (λ > 1e-7 λ_max); s_N = s_E + s_π (resid); "
          "ρπλ = Spearman(π_j, λ_j)."]
    for f in sorted(glob.glob(os.path.join(root, "persist_task*.json"))):
        b = os.path.basename(f)[len("persist_task"):-5]
        t, suf = (b.split("_", 1) + [""])[:2]
        L += table2(root, int(t), "_" + suf if suf else "")
    L += ["", "## Q3. SNR(t) = B/B_noise at B = 128 sequences, task_1 (bnoise_llm.py defaults: layers 4, 11, all 7 "
          "modules, K 256 draws x b 4 packed train-tail sequences at offset 511416, jackknife ±; same estimator and "
          "rescaling as the LLM points of results/lora_teacher_ce/snr_schedule_summary.txt)"]
    L += table3(root)
    txt = "\n".join(L) + "\n"
    open(out, "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
