"""Score the pre-registered theta held-out checks (docs/plans/theta_preregistration.md) with the frozen model.

Per arm and metric at its s4500 state, L(t) = L_bulk(t) + L_res(t) + L_sig(t) at t in TS (scoring.log A1):
  L_bulk  power law fit to the cross-fit deflated moments (tau, mu2, mu3) of the m3 unit; m3fit.py's e_grid / fit_powerlaw
          and xf_fit.py's stab_limit / loss_pl, exec'd verbatim from those files.
  L_res   20 count-1 nodes at the eigenvalues of T_B (k64 SLQ unit, probe seed 1000), as xf_fit.py resolved().
  L_sig   remaining head reservoir, traj.py signal_traj exec'd verbatim (c = 1), with NU_RUN = the run's nu = 0.0706
          (ladder.py's normalisation for the lr-0.12 Nesterov runs); m pooled (xf_fit 'total') and m median.
Checks H1-H3 and the pass rule as in the pre-registration; the measured values are read from the logs it names.
# SPLIT: n/a, fits moments measured on GN sets B, C, D (Q selected on A) and re-evaluates cross-fit rules; selects nothing
usage: OMP_NUM_THREADS=4 python score.py
"""
import json, math, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..")
WT = "/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3/results/metric_score_full"
T, BETA = 9000, 0.9
TS = (2000, 4500, 7000, 9000)
NU = 0.0706


def defs(path, names, ns):
    src = open(path).read()
    code = "\n".join(src[src.index(k):src.index("\n\n\n", src.index(k))] for k in names)
    exec(compile(code, os.path.basename(path), "exec"), ns)


ns = {"json": json, "math": math, "os": os, "np": np, "T": T, "BETA": BETA, "TS": TS, "eta": 1 - np.arange(T) / T}
from scipy import optimize  # noqa: E402
ns["optimize"] = optimize
defs(os.path.join(R, "bulk_spread", "m3fit.py"), ("def e_grid", "def fit_lotail", "def pl_mom", "def fit_powerlaw"), ns)
defs(os.path.join(R, "theta_ladder_xf", "xf_fit.py"), ("def stab_limit", "def loss_pl"), ns)
ZCRIT = ns["stab_limit"]()
ZMAX = min(1.6e4, 0.999 * ZCRIT)
ZG = np.logspace(-4, math.log10(ZMAX), 1641)
EG = ns["e_grid"](ZG)
ns.update(ZG=ZG, EG=EG)
assert all(np.isfinite(EG[t]).all() for t in TS)

# traj.py signal: exec its signal_traj with this module's globals (fx, step, NU_RUN set per state)
EVAL = np.array(TS)
sg = {"np": np, "math": math, "T": T, "EVAL": EVAL, "NT": 32768, "BL": 30, "OMEGA": 0.79, "NU": NU, "NU_RUN": NU}
defs(os.path.join(R, "delta_traj", "traj.py"), ("def signal_traj",), sg)
S_T = np.array([0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 4500, 6000, 7500, 8500, 9000])
S_LN = np.array([0, 0, .196, .280, .342, .390, .432, .451, .477, .580, .593, .604, .586, .586])
per = {}
for f in ("attn.json", "mlp.json"):
    per.update(json.load(open(os.path.join(R, "head_xf", f)))["per_side"])
mods = sorted({v["module"] for v in per.values()})


def pool(vs):
    m = np.concatenate([np.asarray(v["m_head"]) for v in vs]); t = np.concatenate([np.asarray(v["tau_head"]) for v in vs])
    e = np.concatenate([np.asarray(v["step_energy_head"]) for v in vs])
    return {"m_harm": float((e * m * t).sum() / (e * t).sum()), "m_med": float(np.median(m)),
            "b_xf": sum(v["s2_xf"] for v in vs) / sum(v["n_xf"] for v in vs)}


PM = {md: pool([v for v in per.values() if v["module"] == md]) for md in mods}
SIG = {"pooled": lambda md: (PM[md]["b_xf"], PM[md]["m_harm"]), "median": lambda md: (PM[md]["b_xf"], PM[md]["m_med"])}


def signal(fxpath, rules, step=4500):
    fx = torch.load(fxpath, map_location="cpu", weights_only=False)
    tb = np.arange(0, T, 30) + 15
    sg.update(fx=fx, names=fx["names"], step=step, eta_s=1 - step / T, tb=tb, etab=1 - tb / T,
              s_rel=np.exp(np.interp(tb, S_T, S_LN) - np.interp(step, S_T, S_LN)))
    out = {}
    for rn, f in SIG.items():
        o, _ = sg["signal_traj"](f, 1.0, metrics=tuple(rules))
        out[rn] = {r: {t: float(o[r][i]) for i, t in enumerate(TS)} for r in rules}
    return out


def m3_arm(path):
    J = json.load(open(path))
    assert len(J["m3"]) == 8, (path, len(J["m3"]))
    assert abs(J["nu"] - NU) < 1e-3 and J["eta_now"] == 0.5, (J["nu"], J["eta_now"])
    return J


def bulk(J, keep=None):
    ZF, D = J["zfac"], J["D"]; Db = D - 20
    ns.update(Db=Db, ZF=ZF, NTOK=J.get("ntok_step", 23456.0))   # DEVIATION: current xf_fit.loss_pl reads global NTOK
    P = sorted(J["m3"], key=lambda p: p["seed"])
    idx = range(len(P)) if keep is None else keep
    mo = [np.mean([P[i][k] for i in idx]) for k in ("tau_D", "mu2_CD", "mu3_BCD")]
    f = ns["fit_powerlaw"](*mo)
    L, cover = ns["loss_pl"](f)
    return {t: L[t] for t in TS}, f, cover


def resolved(k64path, ZF, NTOK):
    r = json.load(open(k64path))
    e = np.clip(np.linalg.eigvalsh(np.array(r["probes"][0]["TB"])), 0, None)
    z = ZF * e
    assert z.max() < ZCRIT, z.max()
    ez = ns["e_grid"](z)
    return {t: float(ez[t].sum() / NTOK) for t in TS}, float(z.max())


def arm(name, m3p, k64p, fxp, fxrule):
    J = m3_arm(m3p)
    seeds = sorted(p["seed"] for p in J["m3"])
    Lb, f, cover = bulk(J)
    loo = [bulk(J, [j for j in range(8) if j != i])[0] for i in range(8)]
    Lr, zr = resolved(k64p, J["zfac"], J["ntok_step"])
    s = signal(fxp, [fxrule])
    L = {t: Lb[t] + Lr[t] + s["pooled"][fxrule][t] for t in TS}
    print(f"  {name}: a {f['a']:.3f} z {f['z0']:.3g}..{f['z1']:.4g} resid {f['resid']:.1e} cover {cover:.4f} | "
          + " ".join(f"t{t}: bulk {Lb[t]:.4e} res {Lr[t]:.2e} sig {s['pooled'][fxrule][t]:.3e} [{s['median'][fxrule][t]:.3e}]"
                     for t in TS))
    return dict(name=name, seeds=seeds, bulk=Lb, loo=loo, res=Lr, res_zmax=zr, sig=s["pooled"][fxrule],
                sig_med=s["median"][fxrule], L=L, fit=f, cover=cover, zfac=J["zfac"], D=J["D"], ntok=J["ntok_step"])


def diff(a, b, paired):
    d = {t: a["L"][t] - b["L"][t] for t in TS}
    dm = {t: d[t] - a["sig"][t] + a["sig_med"][t] + b["sig"][t] - b["sig_med"][t] for t in TS}
    se = {}
    for t in TS:
        la, lb = np.array([x[t] for x in a["loo"]]), np.array([x[t] for x in b["loo"]])
        jk = lambda x: math.sqrt(7 / 8 * ((x - x.mean()) ** 2).sum())
        se[t] = jk(la - lb) if paired else math.hypot(jk(la), jk(lb))
    comp = {t: dict(bulk=a["bulk"][t] - b["bulk"][t], res=a["res"][t] - b["res"][t], sig=a["sig"][t] - b["sig"][t])
            for t in TS}
    return d, dm, se, comp


def evals(f):
    d = {}
    for ln in open(os.path.join(R, f)):
        s = ln.strip()
        if s.startswith("{") and '"event": "eval"' in s:
            j = json.loads(s); d[j["step"]] = j["eval_loss"]
    assert len(d) == 36, (f, len(d))
    return d


def tol(p):
    return max(7e-4, 0.3 * abs(p))


if __name__ == "__main__":
    selftest = "--selftest" in sys.argv
    if selftest:   # signal_traj at T with NU_RUN = nu must equal ladder.py's signal_final (matched polon fx, rules polon/th1e-08)
        s = signal(os.path.join(R, "matched_states", "fx_s4500_polon.pt"), ["polon", "th1e-08"])
        lad = {r["metric"]: r for r in json.load(open(os.path.join(R, "matched_states", "ladder.json")))["polon_s4500"]}
        mine = s["pooled"]["th1e-08"][9000] - s["pooled"]["polon"][9000]
        print(f"selftest signal d8 - polon at T: score.py {mine:+.4e} vs ladder.json {lad['th1e-08']['sig_pooled']:+.4e}")
        assert abs(mine - lad["th1e-08"]["sig_pooled"]) < 1e-9 + 1e-6 * abs(mine)
        print("SELFTEST_OK"); sys.exit(0)

    MS = os.path.join(R, "matched_states")
    print(f"recursion stable for z < {ZCRIT:.4g}; grid z <= {ZMAX:.4g}; TS {TS}")
    print("== per-arm model terms (bulk power law, resolved T_B nodes, head signal m pooled [median])")
    l1_own = arm("l1 own (delta 1e-8)", f"{HERE}/m3_l1_s4500_own.json", f"{HERE}/k64_l1_s4500_own.json",
                 f"{HERE}/fx_l1_s4500_l1_l1d4.pt", "l1")
    l1_d4 = arm("l1 delta 1e-4", f"{HERE}/m3_l1_s4500_th0.0001.json", f"{HERE}/k64_l1_s4500_th0.0001.json",
                f"{HERE}/fx_l1_s4500_l1_l1d4.pt", "l1d4")
    polon = arm("polon th0.0001 (matched)", f"{R}/theta_ladder_xf/m3_s4500_th0.0001.json",
                f"{MS}/k64_polon_s4500_th0.0001_p1000.json", f"{MS}/fx_s4500_polon.pt", "polon")
    c_own = arm("cand own", f"{HERE}/m3_cand_s4500_own.json", f"{MS}/k64_cand_s4500_own_p1000.json",
                f"{WT}/fx_s4500_cand.pt", "cand")
    c_pr = arm("cand polonrule", f"{HERE}/m3_cand_s4500_polonrule.json", f"{MS}/k64_cand_s4500_polonrule_p1000.json",
               f"{WT}/fx_s4500_cand.pt", "polon4")
    assert l1_own["seeds"] == l1_d4["seeds"] == c_own["seeds"] == c_pr["seeds"]

    ev = {k: evals(v) for k, v in {"run0": "polon_ablate/run0.out", "run2": "polon_ablate/run2.out",
                                   "l1": "long_pair/lin_cand_l1_lr0.12.out", "cand": "long_pair/lin_cand_lr0.12.out",
                                   "ref1": "polon_seed1/ref.out"}.items()}
    checks = {}
    print("\n== checks: predicted ΔL (m pooled) ± bulk jackknife SE [m median] | components bulk/res/sig | measured | "
          "|pred - meas| vs tol = max(7e-4, 0.3|pred|)")
    # H1
    d, dm, se, comp = diff(l1_d4, l1_own, True)
    rows = []
    for t in TS:
        meas = ev["run2"][t] - ev["l1"][t]
        rows.append(dict(t=t, pred=d[t], pred_median=dm[t], se=se[t], meas=meas, err=abs(d[t] - meas), tol=tol(d[t]),
                         ok=abs(d[t] - meas) <= tol(d[t]), **comp[t]))
    sign_ok = np.sign(d[9000]) == np.sign(rows[-1]["meas"])
    checks["H1"] = dict(rows=rows, sign_ok=bool(sign_ok), passed=bool(all(r["ok"] for r in rows) and sign_ok))
    # H2
    d, dm, se, comp = diff(l1_own, polon, False)
    meas = ev["l1"][9000] - ev["run0"][9000]
    r = dict(t=9000, pred=d[9000], pred_median=dm[9000], se=se[9000], meas=meas, err=abs(d[9000] - meas),
             tol=tol(d[9000]), ok=abs(d[9000] - meas) <= tol(d[9000]), **comp[9000])
    sign_ok = np.sign(d[9000]) == np.sign(meas)
    checks["H2"] = dict(rows=[r], sign_ok=bool(sign_ok), passed=bool(r["ok"] and sign_ok))
    # H3 (sign only)
    d, dm, se, comp = diff(c_own, c_pr, True)
    m0, m1 = ev["cand"][9000] - ev["run0"][9000], ev["cand"][9000] - ev["ref1"][9000]
    r = dict(t=9000, pred=d[9000], pred_median=dm[9000], se=se[9000], meas=[m0, m1], **comp[9000])
    sign_ok = np.sign(d[9000]) == np.sign(m0) == np.sign(m1)
    checks["H3"] = dict(rows=[r], sign_ok=bool(sign_ok), passed=bool(sign_ok))
    for h, c in checks.items():
        for r in c["rows"]:
            ms_ = r["meas"] if not isinstance(r["meas"], list) else r["meas"][0]
            extra = "" if h == "H3" else f" | err {r['err']:.2e} tol {r['tol']:.2e} {'in' if r['ok'] else 'OUT'}"
            print(f"{h} t{r['t']}: pred {r['pred']:+.3e} ± {r['se']:.1e} [{r['pred_median']:+.3e}] | bulk {r['bulk']:+.2e} "
                  f"res {r['res']:+.2e} sig {r['sig']:+.2e} | meas {r['meas'] if h != 'H3' else r['meas']}{extra}")
        print(f"{h}: sign at 9000 {'matches' if c['sign_ok'] else 'DIFFERS'} -> {'PASS' if c['passed'] else 'FAIL'}")
    allp = all(c["passed"] for c in checks.values())
    print(f"\nOVERALL: {'model validated' if allp else 'model not predictive'} "
          f"({sum(c['passed'] for c in checks.values())} of 3 checks pass)")
    out = dict(TS=TS, zcrit=ZCRIT, arms={a["name"]: {k: v for k, v in a.items() if k != "loo"}
                                        for a in (l1_own, l1_d4, polon, c_own, c_pr)}, checks=checks, overall=allp)
    json.dump(out, open(os.path.join(HERE, "score.json"), "w"), indent=1, default=float)
    print("SCORE_OK")
