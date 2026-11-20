"""CE LoRA toy, sweep G: is the curvature along the merged adapter's singular directions correlated with σ_i, and is the
sign set by the optimizer (preconditioner strength) or by training time?

Per LoRA pair k in (m1, m2), s B_k A_k = U Σ Vᵀ (r = 16 directions); h_i = exact GN curvature of the population mean
CE along the unit weight direction u_i v_iᵀ, and its K-FAC factorisation (lora_teacher_ce_batched.sigcurv_record:
16384 fresh examples, the model's own softmax). Reported: Spearman(σ_i, h_i) over the 16 directions, the ratio
h(top 10% σ) / h(bottom 10% σ), Spearman(h^GN, h^KFAC), at t/T in SC_FRACS.

Arms at sweep G (m 128, a 1.5, beta 0.15, N 144000, linear decay, beta1 0.9, eager steps), seed 0:
  dimuon_mfro, nys_mfro    at their sweep-G tuned lr (radius_runs_G.jsonl, bracketed there; TUNED below)
  nys_onesided_mfro        Nystrom merged rule with C_A = C_B = I_r (--precond one-sided): lr GRID x nys_mfro's lr,
                           the probe read at the best final KL of the grid (bracket checked in the summary)
Blackwell only (data fingerprint = lora_teacher_ce_zo.REF_FP, recorded per line).

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_sigma_curv.py run 128 results/sigma_curvature/toy_B128.jsonl
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_sigma_curv.py summary results/sigma_curvature
"""
import glob
import json
import os
import sys
import time

import numpy as np

TUNED = {("nys_mfro", 128): 1.0, ("nys_mfro", 16): 0.3, ("dimuon_mfro", 128): 0.55, ("dimuon_mfro", 16): 0.18}
GRID = (0.35, 0.5, 0.71, 1.0, 1.41, 2.0, 2.83, 4.0, 5.66)
SC_FRACS = (0.05, 0.25, 0.5, 0.75, 1.0)
G_RUNS = "results/lora_teacher_ce/radius_runs_G.jsonl"


def cmd_run(B, out, dev_ok=False):
    import torch
    import ce_mgd as mg
    import lora_teacher_ce_batched as tb
    from ce_rng_device_check import fingerprint
    from lora_teacher_ce_zo import REF_FP
    torch.backends.cuda.matmul.allow_tf32 = False
    B = int(B)
    gpu = torch.cuda.get_device_name(0)
    fp = fingerprint()
    if not dev_ok and fp != REF_FP:
        raise SystemExit(f"data fingerprint {fp!r} != reference {REF_FP!r} (Blackwell only)")
    over = {"N": int(os.environ["SC_N"])} if os.environ.get("SC_N") else {}     # smoke only
    base = mg.g_namespace(**over)
    cells = []
    for op, lr in [(o, TUNED[(o, B)]) for o in ("dimuon_mfro", "nys_mfro")] + \
                  [("nys_onesided_mfro", round(TUNED[("nys_mfro", B)] * m, 6)) for m in GRID]:
        cells.append(tb.cell_namespace(base, opt=op, B=B, m=base.m, lr=lr, seed=0, beta1=None, step_compile=False,
                                       sc_fracs=list(SC_FRACS)))
    t0 = time.time()
    res = tb.run_batch(cells, "cuda", log_every=500)
    sec = time.time() - t0
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "a") as f:
        f.write(json.dumps(dict(cmd="run", B=B, gpu=gpu, fingerprint=fp, sec=round(sec, 1), tuned=TUNED[("nys_mfro", B)],
                                grid=GRID, sc_fracs=SC_FRACS, argv=sys.argv, knobs=over, runs=res,
                                t=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    print(json.dumps(dict(B=B, sec=round(sec, 1), finals={f"{r['opt']}@{r['lr']}": r["final"] for r in res})),
          flush=True)


def _g_final(opt, B, lr):
    if not os.path.exists(G_RUNS):
        return None
    v = [json.loads(l) for l in open(G_RUNS)]
    v = [r["final"] for r in v if r["opt"] == opt and r["B"] == B and r["lr"] == lr and r["seed"] == 0]
    return v[0] if v else None


def cmd_summary(out_dir):
    L = ["PART 2 (CE LoRA toy, sweep G: m 128, a 1.5, beta 0.15, N 144000, r 16, linear decay; seed 0; "
         "scripts/toy/lora_teacher_ce_sigma_curv.py)",
         "per LoRA pair (m1 = d_in -> d_h, m2 = d_h -> V): s B A = U Σ Vᵀ; h_i = exact GN curvature of the population "
         "mean CE along u_i v_iᵀ (16384 fresh examples, model softmax); KFAC = mean(v_iᵀinp)² · mean w_iᵀ(diag p - ppᵀ)w_i",
         "ρ = Spearman(σ_i, h_i) over the 16 directions; t/b = mean h over the 2 largest-σ / 2 smallest-σ directions; "
         "ρGK = Spearman(h^GN, h^KFAC)", ""]
    for f in sorted(glob.glob(os.path.join(out_dir, "toy_B*.jsonl"))):
        for line in open(f):
            rec = json.loads(line)
            B = rec["B"]
            L.append(f"=== B{B}  ({rec['gpu']}; fingerprint {'= REF' if 'Blackwell' in rec['gpu'] else rec['fingerprint']}; "
                     f"{rec['sec']:.0f} s; {f})")
            runs = rec["runs"]
            ones = [r for r in runs if r["opt"] == "nys_onesided_mfro"]
            fin = [(r["lr"], r["final"]) for r in ones]
            ok = [x for x in fin if x[1] is not None]
            best = min(ok, key=lambda x: x[1])
            lrs = [x[0] for x in fin]
            bracketed = lrs.index(best[0]) not in (0, len(lrs) - 1)
            L.append("nys_onesided_mfro lr grid final KL: " + ", ".join(
                f"{lr:g}: {'div' if v is None else f'{v:.5f}'}" for lr, v in fin)
                     + f"  -> best lr {best[0]:g} ({'bracketed' if bracketed else 'AT GRID EDGE: unbracketed'})")
            show = [r for r in runs if r["opt"] != "nys_onesided_mfro"] + [r for r in ones if r["lr"] == best[0]]
            for r in show:
                g = _g_final(r["opt"], B, r["lr"])
                L.append(f"--- {r['opt']} lr {r['lr']:g}: final KL {r['final']:.5f}"
                         + (f" (sweep-G seed-0 record {g:.5f})" if g is not None else ""))
                L.append(f"  {'t/T':>5s} | {'m1 ρGN':>7s} {'ρKFAC':>6s} {'t/b GN':>7s} {'ρGK':>6s} | "
                         f"{'m2 ρGN':>7s} {'ρKFAC':>6s} {'t/b GN':>7s} {'ρGK':>6s} | σmax/σmin m1, m2")
                for p in [p for p in r.get("probes", []) if p.get("kind") == "sigcurv"]:
                    cells = []
                    for m in ("m1", "m2"):
                        q = p[m]
                        cells.append(f"{q['rho_gn']:+7.3f} {q['rho_kfac']:+6.3f} {q['top_bot_gn']:7.3g} "
                                     f"{q['rho_gn_kfac']:+6.3f}")
                    kap = [max(p[m]["sigma"]) / max(min(p[m]["sigma"]), 1e-30) for m in ("m1", "m2")]
                    L.append(f"  {p['frac']:5.2f} | " + " | ".join(cells) + f" | {kap[0]:.3g}, {kap[1]:.3g}")
            L.append("")
    L += summary_pp(out_dir)
    txt = "\n".join(L)
    open(os.path.join(out_dir, "toy_summary.txt"), "w").write(txt + "\n")
    print(txt)


LAM_FLOOR = 1e-7          # eigenvalues below LAM_FLOOR * lam_max are excluded from the power fits


def pp_fit(lam, g, d):
    """gamma, R² of log g_j = gamma log lam_j + c; p, R² of log(d_j / g_j) = -2p log lam_j + c' (OLS over the
    eigendirections with lam_j > LAM_FLOOR lam_max and g_j, d_j > 0)."""
    lam, g, d = (np.asarray(x, float) for x in (lam, g, d))
    m = (lam > LAM_FLOOR * lam.max()) & (g > 0) & (d > 0)
    x = np.log(lam[m])

    def ols(y):
        xc, yc = x - x.mean(), y - y.mean()
        b = (xc * yc).sum() / (xc * xc).sum()
        return b, (xc * yc).sum() ** 2 / ((xc * xc).sum() * (yc * yc).sum())
    gam, r2g = ols(np.log(g[m]))
    slope, r2p = ols(np.log(d[m] / g[m]))
    return dict(gamma=gam, r2_gamma=r2g, p=-slope / 2, r2_p=r2p, gm2p=gam + slope, n=int(m.sum()))


def summary_pp(out_dir):
    files = sorted(glob.glob(os.path.join(out_dir, "toy4_B*.jsonl")))
    if not files:
        return []
    L = ["PART 4 toy: effective preconditioning power. Per pair and factor side, eigvecs v_j / eigvals lam_j of the "
         "exact K-FAC factor (A: input covariance E[inp inpᵀ]; B: output factor E[Jᵀ(diag p - ppᵀ)J]),",
         "g_j = ||G v_j||² (population gradient of the factor at θ_t, 16384 fresh examples), d_j = ||Δ v_j||² (the "
         "realized step θ_t -> θ_t+1 of that factor); OLS on log scale over eigvecs with lam > 1e-7 lam_max:",
         "log g = γ log lam + c, log(d/g) = -2p log lam + c'; γ-2p = slope of log d on log lam; prediction: "
         "sign ρ(σ,h^GN) = sign(γ-2p) (A + B summed per pair; also per side)", ""]
    allrows = []
    for f in files:
        for line in open(f):
            rec = json.loads(line)
            B = rec["B"]
            runs = rec["runs"]
            ones = [r for r in runs if r["opt"] == "nys_onesided_mfro"]
            best = min([r for r in ones if r["final"] is not None], key=lambda r: r["final"])
            L.append(f"=== B{B} ({rec['gpu']}; {f})  columns per module: γA pA (γ-2p)A [R²γ R²p] | γB pB (γ-2p)B "
                     "[R²γ R²p] | ρGN")
            for r in [r for r in runs if r["opt"] != "nys_onesided_mfro"] + [best]:
                L.append(f"--- {r['opt']} lr {r['lr']:g}: final KL {r['final']:.5f}")
                for pr in [p for p in r.get("probes", []) if p.get("kind") == "sigcurv"]:
                    cells = []
                    for m in ("m1", "m2"):
                        q = pr[m]
                        if "pp_A" not in q:
                            continue
                        fa, fb = (pp_fit(**q[f"pp_{s_}"]) for s_ in ("A", "B"))
                        allrows.append(dict(B=B, opt=r["opt"], frac=pr["frac"], m=m, rho=q["rho_gn"], A=fa, B_=fb))
                        cells.append(f"{m} {fa['gamma']:+.2f} {fa['p']:+.2f} {fa['gm2p']:+.2f} [{fa['r2_gamma']:.2f} "
                                     f"{fa['r2_p']:.2f}] | {fb['gamma']:+.2f} {fb['p']:+.2f} {fb['gm2p']:+.2f} "
                                     f"[{fb['r2_gamma']:.2f} {fb['r2_p']:.2f}] | {q['rho_gn']:+.2f}")
                    L.append(f"  t/T {pr['frac']:4.2f}  " + "   ||   ".join(cells))
            L.append("")
    if allrows:
        from scipy.stats import spearmanr
        rho = np.array([x["rho"] for x in allrows])
        for nm, v in (("A", [x["A"]["gm2p"] for x in allrows]), ("B", [x["B_"]["gm2p"] for x in allrows]),
                      ("A+B", [x["A"]["gm2p"] + x["B_"]["gm2p"] for x in allrows])):
            v = np.array(v)
            L.append(f"prediction test over {len(v)} (pair, t, arm, B) rows, side {nm}: sign agreement "
                     f"{np.mean(np.sign(v) == np.sign(rho)):.3f}; Spearman(ρ, γ-2p) {spearmanr(rho, v)[0]:+.3f}")
        L.append("")
    return L


if __name__ == "__main__":
    if sys.argv[1] == "run":
        cmd_run(sys.argv[2], sys.argv[3], dev_ok="--dev_ok" in sys.argv)
    elif sys.argv[1] == "summary":
        cmd_summary(sys.argv[2])
    else:
        raise SystemExit(__doc__)
