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


TUNED_ONESIDED = {128: 0.71, 16: 0.3}     # nys_onesided_mfro best final KL in toy_B{128,16}.jsonl (bracketed grids)


def cmd_persist(B, out, dev_ok=False):
    """PART 5: persistence of factor steps along fixed K-FAC eigvecs (runner pers probe), the three arms at their tuned
    lr. Pass 1 records the final W bases; pass 2 replays the same cells with pers_wbasis = those bases for the merged-W
    accounting (the trajectory is the same: the probes use their own generators; finals compared bit for bit)."""
    import torch
    import ce_mgd as mg
    import lora_teacher_ce_batched as tb
    from ce_rng_device_check import fingerprint
    from lora_teacher_ce_zo import REF_FP
    torch.backends.cuda.matmul.allow_tf32 = False
    B = int(B)
    gpu, fp = torch.cuda.get_device_name(0), fingerprint()
    if not dev_ok and fp != REF_FP:
        raise SystemExit(f"data fingerprint {fp!r} != reference {REF_FP!r} (Blackwell only)")
    over = {"N": int(os.environ["SC_N"])} if os.environ.get("SC_N") else {}     # smoke only
    base = mg.g_namespace(**over)
    arms = [("dimuon_mfro", TUNED[("dimuon_mfro", B)]), ("nys_mfro", TUNED[("nys_mfro", B)]),
            ("nys_onesided_mfro", TUNED_ONESIDED[B])]
    mk = lambda **kw: [tb.cell_namespace(base, opt=o, B=B, m=base.m, lr=lr, seed=0, beta1=None, step_compile=False,
                                         sc_fracs=list(SC_FRACS), pers=True, **kw) for o, lr in arms]
    t0 = time.time()
    r1 = tb.run_batch(mk(), "cuda", log_every=1000)
    t1 = time.time()
    cells = mk()
    for c, r in zip(cells, r1):
        pr = next(p for p in r["probes"] if p["kind"] == "persist")
        c.pers_wbasis = {nm: tuple(torch.tensor(x, device="cuda") for x in pr["UV_final"][nm]) for nm in ("m1", "m2")}
    r2 = tb.run_batch(cells, "cuda", log_every=1000)
    sec = (t1 - t0, time.time() - t1)
    same = [a["final"] == b["final"] and a["curve"] == b["curve"] for a, b in zip(r1, r2)]
    for a, b in zip(r1, r2):                                  # pass 2 contributes the merged-W accounting only
        pa = next(p for p in a["probes"] if p["kind"] == "persist")
        pa["W"] = next(p for p in b["probes"] if p["kind"] == "persist")["W"]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "a") as f:
        f.write(json.dumps(dict(cmd="persist", B=B, gpu=gpu, fingerprint=fp, sec=[round(x, 1) for x in sec],
                                replay_bitwise=same, knobs=over, argv=sys.argv, runs=r1,
                                t=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    print(json.dumps(dict(B=B, sec=sec, replay_bitwise=same, finals={r["opt"]: r["final"] for r in r1},
                          sanity=[next(p for p in r["probes"] if p["kind"] == "persist")["sanity"] for r in r1])),
          flush=True)


def _loglin(x, y, floor):
    """OLS slope and R² of log y on log x over x > floor max(x), y > 0."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = (x > floor * x.max()) & (y > 0)
    lx, ly = np.log(x[m]), np.log(y[m])
    xc, yc = lx - lx.mean(), ly - ly.mean()
    b = (xc * yc).sum() / (xc * xc).sum()
    return float(b), float((xc * yc).sum() ** 2 / ((xc * xc).sum() * (yc * yc).sum())), m


def summary_persist(out_dir):
    from scipy.stats import spearmanr
    files = sorted(glob.glob(os.path.join(out_dir, "toy5_B*.jsonl")))
    if not files:
        return []
    L = ["PART 5 toy: persistence of factor steps along fixed curvature directions",
         "basis: v_j, lam_j = eigvecs / eigvals of the exact K-FAC factor (A: E[inp inpᵀ]; B: E[Jᵀ(diag p - ppᵀ)J]) at a "
         "reference time (ref t/T = 1 or 0.5); window [0, t], n = optimizer steps in it;",
         "E_j = Σ_t ||Δ_t v_j||² (summed step energy), N_j = ||Σ_t Δ_t v_j||² = ||(X_t - X_0) v_j||² (net displacement), "
         "π_j = N_j / (n E_j) ∈ [0, 1] (1 = every step along v_j has the same sign, ~1/n = random walk, 0 = cancel);",
         "s_E, s_π, s_N = OLS slopes of log E, log π, log N on log lam (lam > 1e-7 lam_max), R² in brackets; "
         "s_N = s_E + s_π holds exactly for OLS on one mask (residual shown); ρπλ = Spearman(π_j, lam_j);",
         "ρ = Spearman(σ_i, h^GN_i) of the module's merged W at the window end (part 2). Prediction under test: "
         "s_π < 0 (steep steps cancel), more negative for Nystrom, and sign s_N = sign ρ.",
         "NOTE: N_j / E_j alone is not bounded by 1 (n aligned steps give n); π is normalised by n, which shifts log π by "
         "a constant per window and leaves s_π unchanged.", ""]
    agree = {"A": [], "B": [], "A+B": [], "A_E": [], "B_E": []}
    for f in files:
        for line in open(f):
            rec = json.loads(line)
            L.append(f"=== B{rec['B']} ({rec['gpu']}; fingerprint {'= REF' if 'Blackwell' in rec['gpu'] else rec['fingerprint']};"
                     f" passes {rec['sec']} s; replay bitwise {rec['replay_bitwise']}; {f})")
            for r in rec["runs"]:
                pr = next(p for p in r["probes"] if p["kind"] == "persist")
                sc = {round(p["frac"], 3): p for p in r["probes"] if p["kind"] == "sigcurv"}
                L.append(f"--- {r['opt']} lr {r['lr']:g}: final KL {r['final']:.5f}; sanity: max rel |N online - N "
                         f"endpoint| {pr['sanity']['max_rel_N_online_vs_endpoint']:.1e}, max π {pr['sanity']['max_pt']:.3f}")
                for rk, ref in pr["refs"].items():
                    L.append(f"  ref t/T {ref['frac']:.2f}:  side | window t/T: s_π   (full window [0,T]: s_E [R²] s_π [R²] "
                             "s_N [R²] resid ρπλ | ρ)")
                    for side, sd in ref["sides"].items():
                        lam = sd["lam"]
                        sp = []
                        for w in sd["windows"]:
                            n = next(x["n"] for x in pr["windows"] if x["step"] == w["step"])
                            pi = np.asarray(w["N"]) / np.maximum(n * np.asarray(w["E"]), 1e-300)
                            sp.append(_loglin(lam, pi, 1e-7)[0])
                        w = sd["windows"][-1]
                        n = pr["windows"][-1]["n"]
                        E, N = np.asarray(w["E"]), np.asarray(w["N"])
                        pi = N / np.maximum(n * E, 1e-300)
                        sE, rE, m = _loglin(lam, E, 1e-7)
                        sP, rP, _ = _loglin(lam, pi, 1e-7)
                        sN, rN, _ = _loglin(lam, N, 1e-7)
                        rpl = spearmanr(np.asarray(lam)[m], pi[m])[0]
                        rho = sc[round(pr["windows"][-1]["frac"], 3)][side[:2]]["rho_gn"]
                        if rk == "1":
                            agree[side[2]].append((np.sign(sN), np.sign(rho), r["opt"], rec["B"], side))
                            agree[side[2] + "_E"].append((np.sign(sE), np.sign(rho)))
                        L.append(f"    {side:4s} | " + " ".join(f"{x:+.2f}" for x in sp)
                                 + f"  ({sE:+.2f} [{rE:.2f}] {sP:+.2f} [{rP:.2f}] {sN:+.2f} [{rN:.2f}] "
                                   f"{sN - sE - sP:+.0e} {rpl:+.2f} | {rho:+.2f})")
                if "W" in pr:
                    fin = sc[max(sc)]
                    cells = []
                    for nm in ("m1", "m2"):
                        w = pr["W"][nm][-1]
                        n = pr["windows"][-1]["n"]
                        E, N = np.asarray(w["E"]), np.asarray(w["N"])
                        pi = N / np.maximum(n * E, 1e-300)
                        sg, h = np.asarray(fin[nm]["sigma"]), np.asarray(fin[nm]["h_gn"])
                        cells.append(f"{nm}: ρ(σ,E) {spearmanr(sg, E)[0]:+.2f} ρ(σ,π) {spearmanr(sg, pi)[0]:+.2f} "
                                     f"ρ(h,E) {spearmanr(h, E)[0]:+.2f} ρ(h,π) {spearmanr(h, pi)[0]:+.2f} "
                                     f"π range [{pi.min():.2g}, {pi.max():.2g}]")
                    L.append("  merged W along final u_i v_iᵀ (window [0,T]; N_i = σ_i² since W_0 = 0): " + "; ".join(cells))
            L.append("")
    for k in ("A", "B"):
        v = agree[k]
        if v:
            L.append(f"sign(s_N) = sign(ρ), side {k}, ref t/T 1, window [0,T]: {sum(a == b for a, b, *_ in v)}/{len(v)}; "
                     f"sign(s_E) = sign(ρ): {sum(a == b for a, b in agree[k + '_E'])}/{len(agree[k + '_E'])}")
    L.append("")
    return L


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
    L += summary_persist(out_dir)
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
    elif sys.argv[1] == "persist":
        cmd_persist(sys.argv[2], sys.argv[3], dev_ok="--dev_ok" in sys.argv)
    elif sys.argv[1] == "summary":
        cmd_summary(sys.argv[2])
    else:
        raise SystemExit(__doc__)
