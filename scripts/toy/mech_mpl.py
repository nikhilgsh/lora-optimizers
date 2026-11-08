"""Constant-rate MPL / central-flow readout for the toy ladders (results/toy/mech/drop*.json + pq*.json).

Model per rank:  L(t; S) = L0 + A (S^a t)^(-alpha) + kappa S,  S = run-mean merged step norm S-bar(t).
Vertex at horizon T:  S* = (a alpha A T^(-alpha) / kappa)^(1/(1+a alpha)).

kappa is measured three ways:
  kappa_fit   : free parameter of the fit (all horizons t >= t_min, rates up to rate_cap x eta*)
  kappa_drop  : drop test, (L(T) - L(T+drop)) / (0.9 S_late)  -- a floor linear in S loses 9/10 at eta/10
  kappa_noise : no fit, from the update noise and the per-step first-order gain, for a stationary floor under steps with
                an isotropic effective rate eta_eff = ||E U||^2 / P:   floor = (N / ((1-beta1) sig))^2 P / 4, divided by S
                (N, sig = update-noise probe's scatter and mean norms of U over fresh batches at the final state; P from
                the --pq_probe run with the same seed, last-quarter mean).
Usage: python mech_mpl.py <drop.json> <pq.json> [t_min=250] [rate_cap=4] [fix_L0=0]  (fix_L0=1: L0 = rank-r optimum
from <drop>_lopt.json, written by mech_lopt.py; toy-only)"""
import json, sys
import numpy as np
from scipy.optimize import least_squares


def pq_late(rr, T, lo=5, hi=10):
    pq = rr[str(T)]["pq"]; K = pq["keys"]; s = np.array(pq["sum"])[:, lo:hi].sum(1)
    return {k: s[:, i] / s[:, K.index("n")] for i, k in enumerate(K)}


def fit(X, a_fixed=None, k_fixed=None, L0_fixed=None):
    """X rows (t, S, L). Returns dict of L0, A, alpha, a, kappa, rms. L0_fixed: hold L0 (e.g. the toy's rank-r optimum)."""
    def unpack(p):
        L0, lA, al = p[:3]; i = 3
        L0 = L0_fixed if L0_fixed is not None else L0
        aa = a_fixed if a_fixed is not None else p[i]; i += a_fixed is None
        k = k_fixed if k_fixed is not None else p[i]
        return L0, np.exp(lA), al, aa, k
    def res(p):
        L0, A, al, aa, k = unpack(p)
        return (L0 + A * (X[:, 1] ** aa * X[:, 0]) ** (-al) + k * X[:, 1] - X[:, 2]) / X[:, 2]
    p0 = [0.8 * X[:, 2].min(), np.log(0.1), 0.3] + ([0.8] if a_fixed is None else []) + ([1.0] if k_fixed is None else [])
    lb = [0 if L0_fixed is None else -1, -30, 0.01] + ([0.05] if a_fixed is None else []) + ([0] if k_fixed is None else [])
    ub = [X[:, 2].min(), 20, 5] + ([3] if a_fixed is None else []) + ([1e4] if k_fixed is None else [])
    r = least_squares(res, p0, bounds=(lb, ub))
    L0, A, al, aa, k = unpack(r.x)
    return dict(L0=L0, A=A, alpha=al, a=aa, kappa=k, rms=float(np.sqrt(np.mean(r.fun ** 2))))


def s_star(f, T):
    return (f["a"] * f["alpha"] * f["A"] * T ** (-f["alpha"]) / f["kappa"]) ** (1 / (1 + f["a"] * f["alpha"]))


def main(fdrop, fpq, t_min=250, rate_cap=4.0, fix_L0=0):
    jd, jp = json.load(open(fdrop)), json.load(open(fpq)); lrs = np.array(jd["lrs"]); T = jd["args"]["steps"]
    Lopt = json.load(open(fdrop.replace(".json", "_lopt.json")))["L_opt"] if fix_L0 else None
    beta = jd["args"].get("beta1", 0.0) or 0.0; out = {}
    print(f"{fdrop}: T={T} beta1={beta} t_min={t_min} rates <= {rate_cap} eta*")
    hdr = ("  r   S*_ladder | fit(a free): L0      A       alpha  a     kappa   rms     S*_pred | fit(a=1) S*_pred kappa"
           " | kappa_drop kappa_noise (at eta*) | S*_pred(fit A,alpha,a; kappa_noise)")
    print(hdr)
    for r, rr in jd["res"].items():
        v = rr[str(T)]; L = np.array(v["loss"]); ok = np.isfinite(L) & (L < 10 * np.nanmin(L)); i = int(np.nanargmin(np.where(ok, L, np.inf)))
        sel = [k for k in range(len(lrs)) if ok[k] and lrs[k] <= rate_cap * v["eta_star"]]
        X = np.array([(int(t), rr[t]["Sbar"][k], rr[t]["loss"][k]) for t in rr if int(t) >= t_min for k in sel])
        L0f = Lopt[r] if fix_L0 else None
        f1 = fit(X, L0_fixed=L0f); f2 = fit(X, a_fixed=1.0, L0_fixed=L0f)
        m = pq_late(jp["res"][r], T, 7, 10)                       # last 30%: P, S
        Nsig = np.array(v["noise_probe"])
        k_noise = (Nsig / (1 - beta)) ** 2 * m["P"] / 4 / m["S"]
        drop = np.array(v["drop_floor"]); k_drop = drop / (0.9 * m["S"])
        f3 = dict(f1, kappa=k_noise[i])
        out[r] = dict(S_star=v["S_star"], fit=f1, fit_a1=f2, k_noise=k_noise.tolist(), k_drop=k_drop.tolist(),
                      Sp=s_star(f1, T), Sp_a1=s_star(f2, T), Sp_noise=s_star(f3, T), i=i,
                      drop_losses=v["drop_losses"], Nsig=Nsig.tolist(), P=m["P"].tolist(), S_late=m["S"].tolist())
        print(f"{r:>4} {v['S_star']:.4g}  | {f1['L0']:.4f} {f1['A']:.3g} {f1['alpha']:.3f} {f1['a']:.2f} {f1['kappa']:.4g} {f1['rms']:.4f}"
              f" {s_star(f1, T):.4g} | {s_star(f2, T):.4g} {f2['kappa']:.4g} | {k_drop[i]:.4g} {k_noise[i]:.4g} | {s_star(f3, T):.4g}")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    o = main(a[0], a[1], *(float(x) for x in a[2:]))
    json.dump(o, open(a[0].replace(".json", f"_mpl{'_L0opt' if len(a) > 4 and float(a[4]) else ''}.json"), "w"), indent=1, default=float)
