"""Exact per-mode moment recursion for momentum SGD on a fixed-spectrum quadratic (the central-flow per-mode model).

Mode i: curvature lam_i, initial mean error e_i, gradient-noise variance c_i (per step, batch folded in).
  m' = beta m + (1-beta)(lam x + xi),  x' = x - ell m',  u = x' - x = -ell m'.
Moments (mean, 2x2 covariance) are propagated exactly; no sampling.
Per step: E dL = a + b with a = E[lam x u] (probe slope, noise-free probe), b = 1/2 lam E[u^2] (probe curvature term).
S = ell * sqrt(sum_i E m'^2)  (Frobenius-normalised step: S fixed by ell given the momentum norm).
Outputs per ell: final loss L_T, noise part N_T = 1/2 sum lam Var x, late-half means of a, b, D = -(a+b), S, t* = -a/(2b).
Usage: python permode_cf.py --beta 0.9 --T 2000 ... (see argparse)."""
import argparse, json
import numpy as np


def run(lam, e0, c, ells, beta, T, half=None):
    half = T // 2 if half is None else half
    L = len(ells); n = len(lam)
    ell = ells[:, None]
    mx = np.tile(e0, (L, 1)); mm = np.zeros((L, n))
    Sxx = np.zeros((L, n)); Sxm = np.zeros((L, n)); Smm = np.zeros((L, n))
    acc = {k: np.zeros(L) for k in ("a", "b", "S")}
    for t in range(1, T + 1):
        # m' = beta m + (1-beta) lam x + (1-beta) xi
        k1 = (1 - beta) * lam
        mm2 = beta * mm + k1 * mx
        Smm2 = beta**2 * Smm + 2 * beta * k1 * Sxm + k1**2 * Sxx + (1 - beta)**2 * c
        Sxm2_pre = beta * Sxm + k1 * Sxx            # Cov(x, m')
        # x' = x - ell m'
        mx2 = mx - ell * mm2
        Sxx2 = Sxx - 2 * ell * Sxm2_pre + ell**2 * Smm2
        Sxm2 = Sxm2_pre - ell * Smm2                  # Cov(x', m')
        if t > T - half:
            Eum = -ell * mm2
            Exu = -ell * (mx * mm2 + Sxm2_pre)       # E[x u]
            Euu = ell**2 * (mm2**2 + Smm2)
            acc["a"] += (lam * Exu).sum(1)
            acc["b"] += 0.5 * (lam * Euu).sum(1)
            acc["S"] += ell[:, 0] * np.sqrt((mm2**2 + Smm2).sum(1))
        mx, mm, Sxx, Sxm, Smm = mx2, mm2, Sxx2, Sxm2, Smm2
    out = {k: v / half for k, v in acc.items()}
    out["L"] = 0.5 * (lam * (mx**2 + Sxx)).sum(1)
    out["N"] = 0.5 * (lam * Sxx).sum(1)
    out["Lmean"] = 0.5 * (lam * mx**2).sum(1)
    out["D"] = -(out["a"] + out["b"])
    out["tstar"] = -out["a"] / (2 * out["b"])
    return out


def spectrum(a):
    lam = np.logspace(np.log10(a.lam_min), np.log10(a.lam_max), a.n)
    c = (lam / a.lam_max) ** a.gc
    c *= a.trC / c.sum()
    e2 = (lam / a.lam_max) ** a.ge
    e2 *= a.E0 / (0.5 * (lam * e2).sum())     # initial excess loss E0
    if a.sig_hi is not None:                  # signal only below sig_hi (spectral separation)
        e2[lam > a.sig_hi] = 0; e2 *= a.E0 / (0.5 * (lam * e2).sum())
    if a.noise_lo is not None:                # noise only above noise_lo
        c[lam < a.noise_lo] = 0; c *= a.trC / c.sum()
    return lam, np.sqrt(e2), c


def summarize(a, lam, c, ells, o):
    i = int(np.argmin(o["L"]))
    sm = (1 - a.beta) / (1 + a.beta)
    lamC = (lam * c).sum() / c.sum()
    lo, hi = i, min(len(ells) - 1, i + 9)
    p = np.polyfit(np.log(o["S"][lo:hi + 1]), np.log(o["b"][lo:hi + 1]), 1)[0]
    nu = np.gradient(np.log(o["N"]), np.log(o["S"]))[i]
    dNdlnS = np.gradient(o["N"], np.log(o["S"]))[i]
    dLmdlnS = np.gradient(o["Lmean"], np.log(o["S"]))[i]
    omega_eff = -dLmdlnS / (a.T * o["D"][i])   # progress clock exponent implied at the optimum
    res = dict(ell_star=ells[i], S_star=o["S"][i], tstar=o["tstar"][i], p=p, nu=nu,
               D=o["D"][i], b=o["b"][i], N=o["N"][i], dNdlnS=dNdlnS, omega_eff=omega_eff,
               tauN=o["N"][i] / o["b"][i], tau_closure=1 / (2 * ells[i] * lamC * sm),
               t_closure=0.5 + 1 / (4 * ells[i] * lamC * sm * a.T), edge=i in (0, len(ells) - 1))
    return res, i


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--beta", type=float, default=0.9)
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--lam_min", type=float, default=1e-6)
    ap.add_argument("--lam_max", type=float, default=1.0)
    ap.add_argument("--gc", type=float, default=1.0, help="c(lam) ~ lam^gc (per log-lam bin)")
    ap.add_argument("--ge", type=float, default=-1.0, help="e^2(lam) ~ lam^ge (per log-lam bin)")
    ap.add_argument("--sig_hi", type=float, default=None)
    ap.add_argument("--noise_lo", type=float, default=None)
    ap.add_argument("--trC", type=float, default=1.0)
    ap.add_argument("--E0", type=float, default=1.0)
    ap.add_argument("--ell_lo", type=float, default=1e-4)
    ap.add_argument("--ell_hi", type=float, default=1.0)
    ap.add_argument("--nell", type=int, default=41)
    ap.add_argument("--out", default=None)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    lam, e0, c = spectrum(a)
    ells = np.logspace(np.log10(a.ell_lo), np.log10(a.ell_hi), a.nell)
    o = run(lam, e0, c, ells, a.beta, a.T)
    res, i = summarize(a, lam, c, ells, o)
    print(json.dumps({k: (float(v) if not isinstance(v, bool) else v) for k, v in res.items()}))
    if a.table:
        for j in range(len(ells)):
            print(f"ell {ells[j]:.3e} S {o['S'][j]:.3e} L {o['L'][j]:.5f} N {o['N'][j]:.3e} D {o['D'][j]:.3e} "
                  f"b {o['b'][j]:.3e} t* {o['tstar'][j]:.3f}" + ("  <- best" if j == i else ""))
    if a.out:
        json.dump(dict(args=vars(a), summary={k: float(v) for k, v in res.items()},
                       ells=ells.tolist(), **{k: v.tolist() for k, v in o.items()}), open(a.out, "w"))
