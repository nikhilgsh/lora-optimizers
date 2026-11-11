"""Numerical check of the central-flow formulas for a fixed-length (normalized) momentum step.

Model (docs/notes/shared_step_size_central_flow.md, section 3): n independent curvature modes
lambda_i, iterate x, minibatch gradient lambda*x + xi with xi ~ N(0, c_i), EMA momentum
m <- beta1*m + (1-beta1)*grad, and a step of fixed Frobenius length S:  x <- x - S*m/||m||.

An ensemble of E runs from one initial point gives, per step size S at horizon T:
  EL      ensemble-mean loss
  L_mean  loss at the ensemble-mean iterate (the central flow's mean process)
  F       EL - L_mean, the loss gap (noise floor)
  f2      share of the step's squared length that is noise, E||u - E u||^2 / S^2
  ell     S / E||m||, the effective per-mode learning rate
and the predictions
  F_ell = ell * tr(C) / 4
  F_S   = f * S * sqrt(tr C) / (4 * sqrt(s_m)),   s_m = (1-beta1)/(1+beta1).
CPU only; a few seconds per configuration.
"""
import argparse
import json

import numpy as np


def run(S, lam, c, e0, T, beta1, E, rng, late=200):
    n = lam.size
    x = np.tile(e0, (E, 1))
    m = np.zeros((E, n))
    sd = np.sqrt(c)
    f2_acc, ell_acc, k = 0.0, 0.0, 0
    for t in range(T):
        g = lam * x + sd * rng.standard_normal((E, n))
        m = beta1 * m + (1.0 - beta1) * g
        mn = np.linalg.norm(m, axis=1, keepdims=True)
        u = -S * m / mn
        if t >= T - late:
            du = u - u.mean(axis=0, keepdims=True)
            f2_acc += (du ** 2).sum(axis=1).mean() / S ** 2
            ell_acc += S / mn.mean()
            k += 1
        x = x + u
    loss = 0.5 * (lam * x ** 2).sum(axis=1)
    xbar = x.mean(axis=0)
    L_mean = 0.5 * (lam * xbar ** 2).sum()
    EL = loss.mean()
    return dict(S=S, EL=EL, L_mean=L_mean, F=EL - L_mean, f2=f2_acc / k, ell=ell_acc / k,
                EL_se=loss.std() / np.sqrt(E))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--E", type=int, default=256)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--lam_min", type=float, default=1e-4)
    ap.add_argument("--noise_exp", type=float, default=0.0, help="c_i proportional to lambda_i**noise_exp")
    ap.add_argument("--trC", type=float, default=1.0)
    ap.add_argument("--L0", type=float, default=1.0, help="initial loss, spread log-uniformly over curvature")
    ap.add_argument("--S_min", type=float, default=3e-3)
    ap.add_argument("--S_max", type=float, default=3.0)
    ap.add_argument("--nS", type=int, default=13)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    lam = np.logspace(np.log10(a.lam_min), 0.0, a.n)
    c = lam ** a.noise_exp
    c = c * a.trC / c.sum()
    e0 = np.sqrt(2.0 * (a.L0 / a.n) / lam)          # 0.5*lam*e0^2 = L0/n per mode
    s_m = (1.0 - a.beta1) / (1.0 + a.beta1)
    rng = np.random.default_rng(a.seed)

    rows = []
    for S in np.logspace(np.log10(a.S_min), np.log10(a.S_max), a.nS):
        r = run(S, lam, c, e0, a.T, a.beta1, a.E, rng)
        r["F_ell"] = r["ell"] * a.trC / 4.0
        r["F_S"] = np.sqrt(r["f2"]) * S * np.sqrt(a.trC) / (4.0 * np.sqrt(s_m))
        rows.append(r)
        print({k: float(f"{v:.4g}") for k, v in r.items()}, flush=True)

    lnS = np.log([r["S"] for r in rows])
    EL = np.array([r["EL"] for r in rows])
    Lm = np.array([r["L_mean"] for r in rows])
    F = np.array([r["F"] for r in rows])
    i = int(EL.argmin())
    summ = dict(args=vars(a), s_m=s_m, rows=rows)
    if 0 < i < len(rows) - 1:
        sl = slice(i - 1, i + 2)
        p = np.polyfit(lnS[sl], EL[sl], 2)
        S_star = float(np.exp(-p[1] / (2 * p[0])))
        beta_p = float(-(Lm[i + 1] - Lm[i - 1]) / (lnS[i + 1] - lnS[i - 1]))
        nu = float((np.log(F[i + 1]) - np.log(F[i - 1])) / (lnS[i + 1] - lnS[i - 1]))
        f_star = float(np.sqrt(rows[i]["f2"]))
        summ.update(S_star=S_star, beta_p=beta_p, nu=nu, F_star=float(F[i]),
                    beta_over_nuF=beta_p / (nu * float(F[i])),
                    S_star_pred=4.0 * np.sqrt(s_m) * beta_p / (f_star * np.sqrt(a.trC)),
                    bowl_curv=float(2 * p[0]))
        print({k: v for k, v in summ.items() if k not in ("rows", "args")})
    else:
        print("no interior optimum on this grid")
    with open(a.out, "w") as fh:
        json.dump(summ, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
