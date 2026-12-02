"""Three cross-fit bulk moments -> bulk shapes -> noise-loss annealing and the d8 - polon tail gap.

Input: m3_{metric}.json (bspread_wrap.py MS_MODE=m3): per probe u = P z (P = I - QQ^T, Q the A-Krylov basis),
tau = tr(P M_D P), mu2 = tr(P M_C P M_D P), mu3 = tr(P M_B P M_C P M_D P) on GN sets B, C, D = [64,128), [128,192),
[192,256), all disjoint from A = [0,64) (unbiased given Q). Probes seeds 5000+ are shared by both arms (paired).
Moment-ratio z scales: z2 = zfac mu2/tau (second-moment-weighted mean z), z3 = zfac mu3/mu2 (third-moment-weighted).
Shapes with count D_b = D - 20 matching (tau, mu2, mu3):
  lo+tail   D_b - r eigenvalues at lambda_lo, r at lambda_hi
  powerlaw  n(lambda) = C lambda^-a on [l0, l1]
f applied on a fine grid (power law) or at the two nodes, via the traj.py EMA-Nesterov recursion (c = 1).
# SPLIT: n/a, reads cross-fit moments (Q from A; moments on B, C, D); selects nothing
usage: OMP_NUM_THREADS=4 python m3fit.py
"""
import json, math, os
import numpy as np
from scipy import optimize

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..")
T, BETA = 9000, 0.9
eta = 1 - np.arange(T) / T
TS = (2000, 3500, 5000, 6000, 7000, 8000, 9000)
tail = json.load(open(os.path.join(R, "late_deficit", "tail.json")))
meas = {k: {int(t): v for t, v in r.items()} for k, r in tail["meas"].items()}
sig = {int(t): v["dDs"] for t, v in tail["model"]["as_run"]["rows"].items()}


def e_grid(z):
    z = np.asarray(z, float); S1 = eta.sum(); b = BETA; b2 = b * b
    Cxx = np.zeros_like(z); Cxm = np.zeros_like(z); Cmm = np.zeros_like(z); res = {}
    for t in range(T):
        q = z * eta[t] / (2 * S1)
        a_, bm, bx, c_ = 1 - q * (1 - b2), -q * b2, -q * (1 - b2), (1 - b)
        Cxx, Cxm, Cmm = (a_ * a_ * Cxx + 2 * a_ * bm * Cxm + bm * bm * Cmm + bx * bx,
                         a_ * c_ * Cxx + (a_ * b + bm * c_) * Cxm + bm * b * Cmm + bx * (1 - b),
                         c_ * c_ * Cxx + 2 * c_ * b * Cxm + b * b * Cmm + (1 - b) ** 2)
        if t + 1 in TS:
            res[t + 1] = 0.5 * Cxx
    return res


J = {m: json.load(open(os.path.join(HERE, f"m3_{m}.json"))) for m in ("polon", "polon_d8")
     if os.path.exists(os.path.join(HERE, f"m3_{m}.json"))}
meta = next(iter(J.values())); ZF, NTOK, D = meta["zfac"], meta["ntok_step"], meta["D"]
Db = D - 20
ZG = np.logspace(-4, 4.2, 1641)                 # z <= 1.6e4: the discrete recursion is finite there (asserted)
EG = e_grid(ZG)
assert all(np.isfinite(EG[t]).all() for t in TS)

seeds = sorted(set.intersection(*[{p["seed"] for p in j["m3"]} for j in J.values()]))
A = {m: {k: np.array([next(p[k] for p in J[m]["m3"] if p["seed"] == s) for s in seeds]) for k in ("tau_D", "mu2_CD", "mu3_BCD")}
     for m in J}
n = len(seeds); out = {"moments": {}, "fits": {}, "paired": {}}


def jk(f, *xs):
    est = f(*[x.mean() for x in xs]); loo = np.array([f(*[(x.sum() - x[i]) / (n - 1) for x in xs]) for i in range(n)])
    return est, math.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum())


print(f"== 1. cross-fit bulk moments ({n} paired probes; ± probe SE / jackknife)")
for m in J:
    t_, m2, m3 = A[m]["tau_D"], A[m]["mu2_CD"], A[m]["mu3_BCD"]
    se = lambda x: x.std(ddof=1) / math.sqrt(n)
    z2 = jk(lambda a, b: ZF * b / a, t_, m2); z3 = jk(lambda b, c: ZF * c / b, m2, m3)
    out["moments"][m] = dict(tau=t_.mean(), mu2=m2.mean(), mu3=m3.mean(), z2=z2, z3=z3)
    print(f"  {m:8s} tau {t_.mean():.4e}±{se(t_):.1e} mu2 {m2.mean():.3e}±{se(m2):.1e} mu3 {m3.mean():.3e}±{se(m3):.1e} | "
          f"z2 = zfac mu2/tau {z2[0]:.1f}±{z2[1]:.1f} | z3 = zfac mu3/mu2 {z3[0]:.0f}±{z3[1]:.0f}")
if len(J) == 2:
    P_, Q_ = A["polon"], A["polon_d8"]
    for k in ("tau_D", "mu2_CD", "mu3_BCD"):
        v, s = jk(lambda a, b: b / a, P_[k], Q_[k]); print(f"  paired d8/polon {k}: {v:.4f}±{s:.4f}")


def fit_lotail(tau, m2, m3):
    def res(x):
        llo, lhi, lr = x; lo, hi, r = math.exp(llo), math.exp(lhi), math.exp(lr)
        return [math.log(((Db - r) * lo ** k + r * hi ** k) / v) for k, v in ((1, tau), (2, m2), (3, m3))]
    x0 = [math.log(tau / Db), math.log(m3 / m2), math.log(m2 ** 3 / m3 ** 2)]
    s = optimize.least_squares(res, x0, xtol=1e-14, ftol=1e-14)
    lo, hi, r = np.exp(s.x)
    return dict(lam_lo=lo, lam_hi=hi, r=r, z_lo=ZF * lo, z_hi=ZF * hi, resid=float(np.abs(s.fun).max()))


def pl_mom(a, l0, l1, k):
    p = k - a + 1
    return (l1 ** p - l0 ** p) / p if abs(p) > 1e-9 else math.log(l1 / l0)


def fit_powerlaw(tau, m2, m3):
    def res(x):
        a, ll0, ll1 = x; l0, l1 = math.exp(ll0), math.exp(ll0 + math.exp(ll1))
        C = Db / pl_mom(a, l0, l1, 0)
        return [math.log(C * pl_mom(a, l0, l1, k) / v) for k, v in ((1, tau), (2, m2), (3, m3))]
    best = None
    for a0 in (1.2, 1.5, 2.0, 2.5, 3.0):
        for d0 in (1.0, 2.0, 3.0):
            try:
                s = optimize.least_squares(res, [a0, math.log(tau / Db / 10), d0], xtol=1e-14, ftol=1e-14)
            except (ValueError, OverflowError):
                continue
            if best is None or s.cost < best.cost:
                best = s
    a, ll0, ll1 = best.x; l0, l1 = math.exp(ll0), math.exp(ll0 + math.exp(ll1))
    return dict(a=a, l0=l0, l1=l1, z0=ZF * l0, z1=ZF * l1, C=Db / pl_mom(a, l0, l1, 0), resid=float(np.abs(best.fun).max()))


def loss_lotail(f):
    e = e_grid([f["z_lo"], f["z_hi"]])
    return {t: ((Db - f["r"]) * e[t][0] + f["r"] * e[t][1]) / NTOK for t in TS}


def loss_powerlaw(f):
    # bin masses of n(lambda) on the z grid (geometric-midpoint edges), f at the grid nodes
    a, l0, l1, C = f["a"], f["l0"], f["l1"], f["C"]
    edges = np.concatenate([[ZG[0] / 1.01], np.sqrt(ZG[1:] * ZG[:-1]), [ZG[-1] * 1.01]]) / ZF
    lo, hi = np.clip(edges[:-1], l0, l1), np.clip(edges[1:], l0, l1)
    p = 1 - a
    mass = C * ((hi ** p - lo ** p) / p if abs(p) > 1e-9 else np.log(hi / lo))
    assert abs(mass.sum() / Db - 1) < 1e-3, mass.sum() / Db
    return {t: float((mass * EG[t]).sum()) / NTOK for t in TS}


print("\n== 2. three-moment shapes per arm: fits, noise loss, retained e(9000)/e(5000), tail drop D_n(5000)")
Ls = {}
for m in J:
    mo = out["moments"][m]
    for name, fit, lossf in (("lo+tail", fit_lotail, loss_lotail), ("powerlaw", fit_powerlaw, loss_powerlaw)):
        f = fit(mo["tau"], mo["mu2"], mo["mu3"]); Lt = lossf(f); Ls[(m, name)] = Lt
        out["fits"][f"{m}_{name}"] = dict(fit=f, L=Lt)
        print(f"  {m:8s} {name:8s} {json.dumps({k: float(f'{v:.4g}') for k, v in f.items()})}")
        key = "s_polon" if m == "polon" else "s_d8"; rows = tail["model"]["as_run"]["rows"]
        Ds = {t: rows[str(t)][key] - rows["9000"][key] for t in TS}            # model signal-reservoir tail drop
        Dm = "D_polon" if m == "polon" else "D_d8"
        out["fits"][f"{m}_{name}"]["D_total_vs_meas"] = {t: (Lt[t] - Lt[9000] + Ds[t], meas["orig(seed0)"][t][Dm],
                                                             meas["rerun(seed1)"][t][Dm]) for t in TS}
        print("      per-arm tail drop D_n + D_s vs measured D (seed0/seed1): " + " ".join(
            f"t{t}: {Lt[t] - Lt[9000] + Ds[t]:.2e} vs {meas['orig(seed0)'][t][Dm]:.2e}/{meas['rerun(seed1)'][t][Dm]:.2e}"
            for t in (2000, 3500, 5000, 7000)))
        print(f"      L_n(2000) {Lt[2000]:.4e} L_n(5000) {Lt[5000]:.4e} L_n(9000) {Lt[9000]:.4e} retained "
              f"{Lt[9000] / Lt[5000]:.3f} | D_n(5000) {Lt[5000] - Lt[9000]:.4e} (measured total polon 3.13e-2 / 3.05e-2)")

if len(J) == 2:
    print("\n== 3. paired d8 - polon: Δ retained and dD_n(t) + signal vs measured seed0 / seed1")
    for name in ("lo+tail", "powerlaw"):
        P_, Q_ = Ls[("polon", name)], Ls[("polon_d8", name)]
        dD = {t: (Q_[t] - Q_[9000]) - (P_[t] - P_[9000]) for t in TS}
        dret = (Q_[9000] - P_[9000]) / (Q_[5000] - P_[5000])
        out["paired"][name] = dict(dD=dD, delta_retained=dret)
        print(f"  {name:8s}: ΔL_n(5000) {Q_[5000] - P_[5000]:+.3e} ΔL_n(9000) {Q_[9000] - P_[9000]:+.3e} Δ retained {dret:.3f} | "
              + " ".join(f"t{t}: {dD[t] + sig[t]:+.2e}" for t in TS[:-1]))
    print("  measured:  " + " ".join(f"t{t}: {meas['orig(seed0)'][t]['dD']:+.2e}/{meas['rerun(seed1)'][t]['dD']:+.2e}" for t in TS[:-1]))
json.dump(out, open(os.path.join(HERE, "m3fit.json"), "w"), indent=1, default=float)
print("M3FIT_OK")
