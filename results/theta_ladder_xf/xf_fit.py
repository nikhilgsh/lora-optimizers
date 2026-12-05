"""theta ladder and damped_placement sweep arms at polon_seed1 s4500 with a resolved (power-law) bulk instead of the lumped
Lanczos node. Model ΔL(t) of each metric minus polon's, t in TS, spectrum held at the s4500 state over the whole run.

Metrics: rungs th<theta> (d-side D = q/max q + θ inside rdinv, polon's U, K held; θ_polon = δ = 1e-4) and arms
raw<k> / wht<k> (optim.py damped_placement raw / whitened, damped_theta_rule fixed, θ̃ = k δ; xf_ladder.py).
  bulk      power law n(lambda) = C lambda^-a on [l0, l1], D_b = D - 20 eigenvalues, fit exactly to the cross-fit deflated
            moments (tau, mu2, mu3) of m3_s4500_<metric>.json (xf_ladder.py MS_MODE=m3; results/bulk_spread/m3fit.py
            fit_powerlaw / e_grid, exec'd verbatim); L_bulk(t) = sum_bins mass * e_z(t) / N_tok with the traj.py
            EMA-Nesterov recursion (beta 0.9, eta_t = 1 - t/T, c = 1). z grid widened from m3fit's 1.6e4 cap to the
            recursion's stability limit at the same point density.
  resolved  the 20 directions of Q (A's Krylov space): eigenvalues of the cross-fit compression T_B = Q^T M_B Q, count 1
            each (the complement of D_b): from the m3 json when the unit captured it (MS_M3_TB=1), else from
            results/matched_states/k64_polon_s4500_<metric>_p1000.json (same A, same start seed).
  signal    head-signal term (remaining head reservoir, results/matched_states/ladder.py inputs), time-resolved as
            results/delta_traj/traj.py signal_traj; y[R] from the fx file holding that rule, differenced against polon
            in the SAME fx file (fx_s4500_polon.pt for the coarse rungs, fx_s4500_fine.pt, fx_s4500_arms.pt).
Paired SE: delete-one jackknife over the 8 shared probes (seeds 5000-5007), refitting the power law on each subset for
every metric, on the difference metric - polon. Resolved and signal terms carry no probe SE.
# SPLIT: n/a, fits moments measured on GN sets B, C, D (Q selected on A) and re-evaluates cross-fit rules; selects nothing
usage: OMP_NUM_THREADS=4 python xf_fit.py
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..")
M3DIR = os.environ.get("XF_M3DIR", HERE)          # test hook: read m3 jsons / write xf_fit.json elsewhere
SRC = open(os.path.join(R, "bulk_spread", "m3fit.py")).read()
ns = {"__name__": "m3fit_funcs"}
exec(compile("import json, math, os\nimport numpy as np\nfrom scipy import optimize\n" +
             "\n".join(SRC[SRC.index(k):SRC.index("\n\n\n", SRC.index(k))] for k in
                       ("def e_grid", "def fit_lotail", "def pl_mom", "def fit_powerlaw")), "m3fit_funcs", "exec"), ns)

T, BETA = 9000, 0.9
eta = 1 - np.arange(T) / T
TS = (2000, 4500, 5000, 7000, 9000)
ns.update(T=T, BETA=BETA, eta=eta, TS=TS)
DELTA = 1e-4
RUNGS = ["th1e-08", "th1e-06", "th0.0001", "th0.0003", "th0.001", "th0.003", "th0.01", "th1"]
ARMS = ["raw3", "raw30", "wht3", "wht30"]
REF = "th0.0001"
FXS = {"coarse": os.path.join(R, "matched_states", "fx_s4500_polon.pt"), "xf": os.path.join(HERE, "fx_s4500_xf.pt")}


def label(m):
    if m.startswith("th"):
        return f"θ/δ={float(m[2:]) / DELTA:g}"
    return f"{'raw' if m.startswith('raw') else 'whitened'} θ̃/δ={float(m[3:]):g}"


def stab_limit():
    """Largest z for which the per-step EMA-Nesterov transition at t = 0 (the largest step) is a contraction."""
    S1 = eta.sum(); b = BETA; b2 = b * b
    def rho(z):
        q = z / (2 * S1)
        M = np.array([[1 - q * (1 - b2), -q * b2], [1 - b, b]])     # (x, m) update matrix of e_grid
        return max(abs(np.linalg.eigvals(M)))
    lo, hi = 1.0, 1e8
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if rho(mid) < 1 else (lo, mid)
    return lo


J = {}
for m in RUNGS + ARMS:
    f = os.path.join(M3DIR, f"m3_s4500_{m}.json")
    if os.path.exists(f):
        r = json.load(open(f))
        if len(r.get("m3", [])) >= int(os.environ.get("XF_MINP", "8")):
            J[m] = r
if REF not in J:
    sys.exit(f"reference {REF} missing; have {sorted(J)}")
meta = J[REF]; ZF, NTOK, D = meta["zfac"], meta["ntok_step"], meta["D"]
Db = D - 20
ZCRIT = stab_limit()
ZMAX = 0.999 * ZCRIT
ZG = np.logspace(-4, math.log10(ZMAX), int(round(1641 * (math.log10(ZMAX) + 4) / (4.2 + 4))))
EG = ns["e_grid"](ZG); ns.update(Db=Db, ZF=ZF)
assert all(np.isfinite(EG[t]).all() for t in TS)
print(f"zfac {ZF:.1f} D {D} N_tok {NTOK:.0f}; recursion stable for z < {ZCRIT:.4g} (t = 0 contraction); grid z <= {ZMAX:.4g}")


def loss_pl(f):
    a, l0, l1, C = f["a"], f["l0"], f["l1"], f["C"]
    edges = np.concatenate([[ZG[0] / 1.01], np.sqrt(ZG[1:] * ZG[:-1]), [ZG[-1] * 1.01]]) / ZF
    lo, hi = np.clip(edges[:-1], l0, l1), np.clip(edges[1:], l0, l1)
    p = 1 - a
    mass = C * ((hi ** p - lo ** p) / p if abs(p) > 1e-9 else np.log(hi / lo))
    return {t: float((mass * EG[t]).sum()) / NTOK for t in TS}, mass.sum() / Db


k64 = {}
for m in RUNGS:
    f = os.path.join(R, "matched_states", f"k64_polon_s4500_{m}_p1000.json")
    if os.path.exists(f):
        k64[m] = json.load(open(f))
seeds = sorted(set.intersection(*[{p["seed"] for p in j["m3"]} for j in J.values()]))
n = len(seeds)
print(f"metrics with m3 data: {[m for m in RUNGS + ARMS if m in J]}; shared probe seeds {seeds}")
for m in J:
    assert abs(J[m]["nu"] - 0.0706) < 1e-3 and J[m]["zfac"] == ZF and J[m]["D"] == D, m
    src = "own T_B" if "TB" in J[m] else ("k64 T_B" if m in k64 else "NO T_B")
    extra = ""
    if m in k64:
        a1, a0 = np.array(J[m]["alpha"]), np.array(k64[m]["probes"][0]["alpha"])
        extra = (f"; alpha vs k64 rule |rel| alpha1 {abs(a1[0] - a0[0]) / abs(a0[0]):.1e}, max over 20 "
                 f"{np.max(np.abs(a1 - a0) / np.abs(a0)):.1e}")
    print(f"  {m:8s} ({label(m)}): resolved from {src}; orth {J[m]['orth_err']:.1e}{extra}")
A = {m: {k: np.array([next(p[k] for p in J[m]["m3"] if p["seed"] == s) for s in seeds]) for k in ("tau_D", "mu2_CD", "mu3_BCD")}
     for m in J}


def resolved(m):
    TB = J[m]["TB"] if "TB" in J[m] else (k64[m]["probes"][0]["TB"] if m in k64 else None)
    if TB is None:
        return {t: float("nan") for t in TS}, float("nan"), float("nan")
    e = np.clip(np.linalg.eigvalsh(np.array(TB)), 0, None)
    z = ZF * e
    assert z.max() < ZCRIT, (m, z.max())
    ez = ns["e_grid"](z)
    return {t: float(ez[t].sum() / NTOK) for t in TS}, float(z.max()), float(e.sum())


# ---------- head signal, time-resolved (ladder.py inputs; traj.py signal_traj cumulative form) ----------
LSRC = open(os.path.join(R, "matched_states", "ladder.py")).read()
lns = {"__name__": "ladder_funcs", "R": R}
exec(compile("import json, math, os\nimport numpy as np\nT, NU = 9000, 0.0706\n" +
             LSRC[LSRC.index("# ---------- head signal inputs"):LSRC.index("def paired")], "ladder_funcs", "exec"), lns)


def signal_traj(fx, step, metrics, bm):
    """ladder.py signal_final with the reservoir read at each t in TS (blocks with centre < t), as traj.py signal_traj."""
    names = fx["names"]; eta_s = 1 - step / T; BL, OMEGA, NT, NU = lns["BL"], lns["OMEGA"], lns["NT"], lns["NU"]
    tb = np.arange(0, T, BL) + BL / 2; etab = 1 - tb / T
    s_rel = np.exp(np.interp(tb, lns["S_T"], lns["S_LN"]) - np.interp(step, lns["S_T"], lns["S_LN"]))
    nb = np.array([np.searchsorted(tb, t) for t in TS])
    out = {R_: np.zeros(len(TS)) for R_ in metrics}
    for key, s in fx["side_stats"]["raw"].items():
        b, m = bm(names[key[0]].split(".")[-1])
        tau = s["tau"].double().numpy(); ok = tau > 0; tau = tau[ok]
        cT = s["r"] / NT; sp_peak = s["s_p"] / eta_s; S = s["s_p"] * T / (2 * eta_s)
        th0 = cT / S * math.sqrt(NU * s["trace"] / (math.log(s["d"]) + 0.5772156649))
        R0 = np.where(tau >= 9 * th0, b * cT / (2 * m), 0.0)
        for R_ in metrics:
            y = np.abs(np.asarray(s["y"][R_], dtype=np.float64)[:-1][ok]); y /= math.sqrt(NU * float((tau * y ** 2).sum()))
            dZ = 2 * BL * OMEGA * sp_peak * (etab * s_rel)[:, None] * (y * tau / cT)[None, :]
            Zc = np.vstack([np.zeros(len(tau)), np.cumsum(dZ, 0)])
            out[R_] += (R0[None, :] * np.exp(-Zc[nb])).sum(1)
    return {R_: dict(zip(TS, v.tolist())) for R_, v in out.items()}


SIG = {rn: {} for rn in lns["SIG_ROWS"]}
import torch
for src, fxp in FXS.items():
    if not os.path.exists(fxp):
        print(f"signal: {src} fx file missing ({fxp})")
        continue
    fx = torch.load(fxp, map_location="cpu", weights_only=False)
    if "raw" not in fx["side_stats"]:                 # as ladder.py: an fx file without raw side stats has no y[R]
        print(f"signal: {src} fx file has no raw side stats (incomplete?): skipped")
        continue
    have = set(next(iter(fx["side_stats"]["raw"].values()))["y"].keys())
    want = {m: ("polon" if m == REF else m) for m in RUNGS + ARMS if ("polon" if m == REF else m) in have}
    for rn, f in lns["SIG_ROWS"].items():
        st = signal_traj(fx, 4500, sorted(set(want.values())), f)
        if rn == "pooled":
            chk = lns["signal_final"](fx, 4500, ["polon"], f)["polon"]
            assert abs(chk - st["polon"][9000]) <= 1e-9 * max(1.0, abs(chk)), (chk, st["polon"][9000])
        for m, nm in want.items():
            if m == REF:
                continue
            if m in SIG[rn]:          # the same rule in a second fx file: report the file-to-file reproducibility
                if rn == "pooled":
                    print(f"  signal reproducibility {m}: {src} {st[nm][9000] - st['polon'][9000]:+.3e} vs earlier file "
                          f"{SIG[rn][m][9000]:+.3e}")
                continue
            SIG[rn][m] = {t: st[nm][t] - st["polon"][t] for t in TS}
    print(f"signal: {src} fx gives {sorted(m for m in want if m != REF)}")
for rn in SIG:
    SIG[rn][REF] = {t: 0.0 for t in TS}
print("signal ΔL(t) vs polon, m pooled: " + "; ".join(f"{m} " + "/".join(f"{SIG['pooled'][m][t]:+.2e}" for t in (2000, 4500, 7000, 9000)) for m in RUNGS + ARMS if m in SIG["pooled"]) + " (t = 2000/4500/7000/9000)")

out = {"zcrit": ZCRIT, "seeds": seeds, "TS": TS, "metrics": {}}
print(f"\n== 1. cross-fit deflated bulk moments ({n} shared probes; mean ± probe SE) and the power-law fit")
print("metric | tau | mu2 | mu3 | z2 = zfac mu2/tau | z3 = zfac mu3/mu2 | a | z0 .. z1 | fit resid | grid cover | z1 < z_crit")
fits = {}
for m in [x for x in RUNGS + ARMS if x in J]:
    t_, m2, m3 = (A[m][k] for k in ("tau_D", "mu2_CD", "mu3_BCD"))
    se = lambda x: x.std(ddof=1) / math.sqrt(n)
    f = ns["fit_powerlaw"](t_.mean(), m2.mean(), m3.mean())
    L, cover = loss_pl(f)
    loo = []
    for i in range(n):
        keep = np.arange(n) != i
        fi = ns["fit_powerlaw"](t_[keep].mean(), m2[keep].mean(), m3[keep].mean())
        loo.append([loss_pl(fi)[0][t] for t in TS])
    res_L, res_zmax, res_tr = resolved(m)
    fits[m] = dict(L=L, loo=np.array(loo), res=res_L)
    rr = dict(label=label(m), tau=t_.mean(), tau_se=se(t_), mu2=m2.mean(), mu2_se=se(m2), mu3=m3.mean(), mu3_se=se(m3),
              z2=ZF * m2.mean() / t_.mean(), z3=ZF * m3.mean() / m2.mean(), powerlaw=f, grid_cover=cover,
              L_bulk=L, L_resolved=res_L, resolved_zmax=res_zmax, resolved_trace=res_tr,
              stable=bool(f["z1"] < ZCRIT))
    out["metrics"][m] = rr
    print(f"{m:8s} {label(m):18s} | {rr['tau']:.4e}±{rr['tau_se']:.1e} | {rr['mu2']:.3e}±{rr['mu2_se']:.1e} | "
          f"{rr['mu3']:.3e}±{rr['mu3_se']:.1e} | {rr['z2']:.0f} | {rr['z3']:.0f} | {f['a']:.3f} | {f['z0']:.3g} .. {f['z1']:.4g} | "
          f"{f['resid']:.1e} | {cover:.4f} | {'yes' if rr['stable'] else 'NO'}")
    print(f"{'':28s} L_bulk(5000) {L[5000]:.4e} L_bulk(9000) {L[9000]:.4e} | resolved L(9000) {res_L[9000]:.3e}, z max "
          f"{res_zmax:.0f}, tr T_B {res_tr:.3e}")

F0 = fits[REF]


def delta_row(m):
    Fm = fits[m]; row = {"metric": m, "label": label(m)}
    for j, t in enumerate(TS):
        db = Fm["L"][t] - F0["L"][t]
        d_loo = Fm["loo"][:, j] - F0["loo"][:, j]
        se = math.sqrt((n - 1) / n * ((d_loo - d_loo.mean()) ** 2).sum())
        dres = Fm["res"][t] - F0["res"][t]
        sp = SIG["pooled"].get(m, {}).get(t, float("nan")); sm = SIG["median"].get(m, {}).get(t, float("nan"))
        row[t] = dict(bulk=db, se=se, resolved=dres, signal=sp, signal_median=sm, total=db + dres + sp,
                      total_median=db + dres + sm)
    return row


rows = {m: delta_row(m) for m in fits}
out["rows"] = rows
hdr = "metric | bulk ± jackknife SE | resolved | signal pooled [median] | total pooled [median]"
for t in (9000, 7000, 4500, 2000):
    print(f"\n== 2. ΔL(t) − ΔL(polon) at t = {t}: {hdr}")
    for m in [x for x in RUNGS + ARMS if x in rows]:
        r = rows[m][t]
        print(f"{m:8s} {label(m):18s} | {r['bulk']:+.3e} ± {r['se']:.1e} | {r['resolved']:+.2e} | {r['signal']:+.3e} "
              f"[{r['signal_median']:+.3e}] | {r['total']:+.3e} [{r['total_median']:+.3e}]")

lad = [m for m in RUNGS if m in rows and np.isfinite(rows[m][9000]["total"])]
if len(lad) >= 3:
    tr = np.array([float(m[2:]) / DELTA for m in lad]); tv = np.array([rows[m][9000]["total"] for m in lad])
    i = int(np.argmin(tv))
    lt = np.log10(tr); lg = np.linspace(lt.min(), lt.max(), 8001); tg = np.interp(lg, lt, tv)
    inb = tg <= tv.min() + 7e-4
    band = (10 ** lg[inb].min(), 10 ** lg[inb].max())
    bracketed = 0 < i < len(lad) - 1
    print(f"\nrung argmin at T: θ/δ = {tr[i]:g}, total {tv[i]:+.3e} ± {rows[lad[i]][9000]['se']:.1e}; bracketed by rungs: "
          f"{bracketed}; rungs present {tr.tolist()}")
    print(f"θ band where total <= min + 7e-4 (piecewise-linear in log θ between rungs): θ/δ {band[0]:.3g} .. {band[1]:.3g}"
          f"{' (touches the ladder edge)' if band[0] == tr.min() or band[1] == tr.max() else ''}")
    out["argmin"] = dict(metric=lad[i], theta_ratio=tr[i], total=tv[i], bracketed=bracketed, band_7e4=band)
json.dump(out, open(os.path.join(M3DIR, "xf_fit.json"), "w"), indent=1, default=float)
print("XF_FIT_OK")
