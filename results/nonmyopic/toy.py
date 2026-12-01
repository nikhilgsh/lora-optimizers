"""Algebra check of the fixed-shape closed forms on a diagonal noisy quadratic (CPU, seconds).

Per config: d directions, n_j = τ_j (noise-dominated), h_j = n_j / c (curvature ∝ τ), s_j² = σ̄ n_j w_j (w = 1 or
log-normal scatter, mean 1), σ̄ = 0.05 ν (signal 5% of the step's noise energy). Linear decay ε_t = ε0(1 - t/T).
The objective is separable with one norm constraint Σ y² ν n = 1, so the exact optimum is: per direction, minimize
L_j(y) + μ ν n_j y² on a log grid of y (exact loss tabulated), then bisect μ to meet the norm.
Rules compared (all renormalized to the norm):
    opt_mom    exact optimum of the discrete EMA-Nesterov loss
    opt_cont   exact optimum of the continuum loss (nm.loss_cont)
    slow       y = (S/c₁) SNR/(h + θ), θ fixed by the norm  (identical to the myopic rule at fixed shape)
    stiff/slow per-direction formulas evaluated at opt_mom's μ (reported as ratios, not as rules)
    dinv*      plain damped inverse y ∝ 1/(h + θ*), θ* = 2μν/c₁ from opt_cont's μ
    polon      y ∝ 1/n (undamped inverse of T; level-1 PPCA of a T whitened by its own diagonal)
    ident      y ∝ 1
"""
import json
import math
import sys
import time

import numpy as np
from scipy.special import lambertw

import nm


def config(name, d=200, alpha=1.2, c=1.0, T=2000, eps0=1.0, scatter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    tau = np.arange(1, d + 1, dtype=np.float64) ** -alpha
    n = tau.copy()
    h = n / c
    w = np.exp(scatter * rng.standard_normal(d) - scatter ** 2 / 2) if scatter > 0 else np.ones(d)
    sig = 0.05 * nm.NU
    s2 = sig * n * w
    return dict(name=name, tau=tau, n=n, h=h, s2=s2, T=T, eps0=eps0, c=c)


def normalize(y, n):
    return y / math.sqrt(float((y ** 2 * nm.NU * n).sum()))


def solve_grid(Lgrid, ygrid, n):
    """Lgrid (d, G) exact per-direction losses at ygrid (d, G). Returns (y, μ)."""
    def pick(mu):
        obj = Lgrid + mu * nm.NU * n[:, None] * ygrid ** 2
        k = obj.argmin(1)
        return ygrid[np.arange(len(n)), k]
    def nrm(mu):
        return (pick(mu) ** 2 * nm.NU * n).sum()
    lo, hi = 0.0, 1.0
    while nrm(hi) > 1:
        hi *= 4
    if nrm(lo) < 1:                       # the budget exceeds what the loss can use: μ < 0 (negative damping)
        lo, hi = -1e-12, 0.0
        while nrm(lo) < 1 and lo > -1e6:
            lo *= 4
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if (pick(mid) ** 2 * nm.NU * n).sum() > 1 else (lo, mid)
    mu = 0.5 * (lo + hi)
    return normalize(pick(mu), n), mu


def run(cfg, G=240):
    h, n, s2, T, eps0 = cfg["h"], cfg["n"], cfg["s2"], cfg["T"], cfg["eps0"]
    S, c1 = eps0 * T / 2, eps0 ** 2 * T / 3
    x0 = np.sqrt(s2) / h
    snr = s2 / n
    ymax = 1.0 / np.sqrt(nm.NU * n)                     # the whole norm on one direction
    ygrid = ymax[:, None] * np.logspace(-6, 0, G)[None, :]
    eps = eps0 * (1 - np.arange(T) / T)
    t0 = time.time()
    Lmom = nm.loss_mom_exact(eps[:, None, None] * ygrid[None], h[:, None], n[:, None], x0[:, None])
    Lcont = nm.loss_cont(ygrid, h[:, None], n[:, None], s2[:, None], eps0, T)
    t_grid = time.time() - t0
    y_mom, mu_mom = solve_grid(Lmom, ygrid, n)
    y_cont, mu_cont = solve_grid(Lcont, ygrid, n)

    def slow_rule(theta):
        return (S / c1) * snr / (h + theta)
    # slow / myopic: θ from the norm (bisection on θ > -min h)
    lo, hi = -h.min() * (1 - 1e-9), 1.0
    while (slow_rule(hi) ** 2 * nm.NU * n).sum() > 1:
        hi *= 4
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if (slow_rule(mid) ** 2 * nm.NU * n).sum() > 1 else (lo, mid)
    th_slow = 0.5 * (lo + hi)
    th_star = 2 * mu_cont * nm.NU / c1
    rules = {
        "opt_mom": y_mom,
        "opt_cont": y_cont,
        "slow(=myopic)": normalize(slow_rule(th_slow), n),
        "dinv(θ*)": normalize(1 / (h + th_star), n),
        "polon(1/n)": normalize(1 / n, n),
        "ident": normalize(np.ones_like(n), n),
    }
    out = {}
    for k, y in rules.items():
        Lm = nm.loss_mom_exact(eps[:, None] * y[None], h, n, x0).sum()
        Lc = nm.loss_cont(y, h, n, s2, eps0, T).sum()
        out[k] = (Lm, Lc)
    # per-direction closed forms at the optimum's multiplier (continuum μ)
    z_opt = y_cont * h * eps0 * T
    y_slow_pd = (S / c1) * snr / (h + th_star)
    beta = h * S ** 2 * snr / (mu_cont * nm.NU)
    y_stiff_pd = np.real(lambertw(np.maximum(beta, 0))) / (2 * h * S)
    # unified KKT residual: S SNR e^{-z} = c₁ y (h ψ(z) + θ*)
    kkt = S * snr * np.exp(-z_opt) / (c1 * y_cont * (h * nm.psi(z_opt) + th_star))
    bands = {"z<0.3": z_opt < 0.3, "0.3<=z<3": (z_opt >= 0.3) & (z_opt < 3), "z>=3": z_opt >= 3}
    pd = {}
    for b, m in bands.items():
        if m.sum() == 0:
            continue
        pd[b] = dict(count=int(m.sum()),
                     slow_ratio_med=float(np.median(y_slow_pd[m] / y_cont[m])),
                     stiff_ratio_med=float(np.median(y_stiff_pd[m] / y_cont[m])),
                     kkt_med=float(np.median(kkt[m])))
    z_tr = 1.5 * T * snr * h / (h + th_star)               # slow-regime transition variable
    return dict(name=cfg["name"], t_grid=t_grid, theta_star=th_star, theta_slow=th_slow, mu=mu_cont,
                h_med=float(np.median(h)), h_max=float(h.max()), losses=out, perdir=pd,
                z_opt_range=(float(z_opt.min()), float(np.median(z_opt)), float(z_opt.max())),
                ztr_med=float(np.median(z_tr)), mom_vs_cont_y=float(np.median(np.abs(np.log(y_mom / y_cont)))))


def selfcheck(T=2000):
    """Continuum loss (1) against the exact recursions on one direction (h = n = 1, s² = 0.01, ε0 = 1)."""
    eps = 1 - np.arange(T) / T
    for y in (1e-4, 1e-3, 3e-3):
        q = (eps * y)[:, None]
        lc = nm.loss_cont(y, 1.0, 1.0, 0.01, 1.0, T)
        ls = nm.loss_sgd_exact(q, np.array([1.0]), 1.0, 0.1)[0]
        lm = nm.loss_mom_exact(q, np.array([1.0]), 1.0, 0.1)[0]
        print(f"selfcheck z={y * T:.1f}: cont/sgd-1 {lc / ls - 1:+.2e}  cont/mom-1 {lc / lm - 1:+.2e}")


def main():
    selfcheck()
    cfgs = [config("uniform SNR, c=30", c=30.0), config("scattered SNR (σ=1), c=30", c=30.0, scatter=1.0),
            config("uniform SNR, c=300", c=300.0), config("uniform SNR, c=3 (over budget)", c=3.0)]
    res = []
    for cfg in cfgs:
        r = run(cfg)
        res.append(r)
        base = r["losses"]["opt_mom"][0]
        print(f"\n== {r['name']}: θ* {r['theta_star']:.3e}, θ_slow {r['theta_slow']:.3e}, h med {r['h_med']:.2e} "
              f"max {r['h_max']:.2e}; z_opt min/med/max {r['z_opt_range'][0]:.2e}/{r['z_opt_range'][1]:.2e}/"
              f"{r['z_opt_range'][2]:.2e}; median |log y_mom/y_cont| {r['mom_vs_cont_y']:.3f}; grid {r['t_grid']:.1f}s")
        print(f"   {'rule':16s} {'L_mom':>12s} {'L_cont':>12s} {'excess vs opt_mom':>18s}")
        for k, (Lm, Lc) in r["losses"].items():
            print(f"   {k:16s} {Lm:12.6e} {Lc:12.6e} {(Lm - base) / base:18.3%}")
        for b, v in r["perdir"].items():
            print(f"   band {b:9s} n={v['count']:3d}  y_slow/y_opt {v['slow_ratio_med']:.3f}  "
                  f"y_stiff/y_opt {v['stiff_ratio_med']:.3f}  KKT residual ratio {v['kkt_med']:.3f}")
    json.dump(res, open("toy.json", "w"), indent=1, default=float)
    print("\nTOY_OK")


if __name__ == "__main__":
    sys.exit(main())
