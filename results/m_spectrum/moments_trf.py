"""tr f(M) from the cross-fit Hutchinson moments of mspec_wrap.py MS_MODE=moments.

f in z units: F(z) = z^2 phi(z), z = zfac * lambda; sum_i F(z_i) = 4 S^2 tr f(M) (theta_derivation.md (1)).
Approximation: F(z) ~ z q(z), q a polynomial of degree J-1 fitted to F(z)/z = z phi(z) on [0, zmax] (least squares on
Chebyshev nodes), so sum_i F(z_i) ~ sum_j c_j zfac^j m_j with m_j the moment estimates. Because every eigenvalue is
>= 0, |sum_i F(z_i) - sum_i z_i q(z_i)| <= eps * sum_i z_i = eps * zfac * m1, eps = max_[0, zmax] |z phi(z) - q(z)|.
zmax: the spectrum's range, taken from the in-sample Lanczos top (an upper bound for the population top per the
cross-fit table). An eigenvalue above zmax voids the bound.
usage: python moments_trf.py <moments json> [<moments json> ...] --zmax Z [--deg J]
"""
# SPLIT: n/a, reads moment estimates already cross-fit on disjoint GN sets (mspec_wrap.py MS_MODE=moments)
import argparse
import importlib.util
import json
import os

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "nm", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "nonmyopic", "nm.py"))
nm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nm)

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--zmax", type=float, required=True)
ap.add_argument("--deg", type=int, default=4, help="number of moments used (J)")
a = ap.parse_args()

recs, meta = [], None
for f in a.files:
    r = json.load(open(f))
    meta = meta or r
    assert r["metric"] == meta["metric"] and abs(r["zfac"] - meta["zfac"]) < 1e-9
    recs += r["moments"]
seeds = [x["seed"] for x in recs]
assert len(set(seeds)) == len(seeds), "duplicate probe seeds"
zf, J = meta["zfac"], a.deg
M = np.array([[x["m1_A"], x["m2"], x["m3"], x["m4"]][:J] for x in recs])            # (P, J), lambda units
Mz = M * zf ** np.arange(1, J + 1)                                                    # z units: sum_i z_i^j

n = 400
t = np.cos(np.pi * (np.arange(n) + 0.5) / n)
zn = (t + 1) * a.zmax / 2
g = zn * nm.phi(zn)
V = np.vander(zn, J, increasing=True)                                                 # q(z) = sum_j c_j z^(j-1)
c, *_ = np.linalg.lstsq(V, g, rcond=None)
zz = np.linspace(0, a.zmax, 200001)
eps = float(np.max(np.abs(zz * nm.phi(zz) - np.vander(zz, J, increasing=True) @ c)))

per = Mz @ c                                                                          # per-probe sum F estimate
est, se = float(per.mean()), float(per.std(ddof=1) / np.sqrt(len(per)))
m_mean = M.mean(0)
m_se = M.std(0, ddof=1) / np.sqrt(len(M))
bound = eps * zf * m_mean[0]
c1S2, ntok = meta["c1_over_S2"], meta["ntok_step"]
Lf = c1S2 / (8 * ntok)
print(f"metric {meta['metric']} k {meta['k']} probes {len(recs)} zfac {zf:.1f} zmax {a.zmax:g} J {J}")
for j in range(4):
    v = [x[k] for x in recs for k in [("m1_A", "m2", "m3", "m4")[j]]]
    print(f"  m{j + 1} (lambda units) {np.mean(v):.5e} +- {np.std(v, ddof=1) / np.sqrt(len(v)):.1e}")
m2in = np.array([x["m2_in_A"] for x in recs])
print(f"  in-sample tr M_A^2 {m2in.mean():.5e} (cross-fit / in-sample {np.mean([x['m2'] for x in recs]) / m2in.mean():.3f})")
print(f"  tr M  {m_mean[0]:.5e}  ->  mean z = tr M * zfac / D = {m_mean[0] * zf / meta['D']:.4f}")
print(f"  sum F(z) = 4S^2 tr f(M): {est:.5e} +- {se:.1e} (probe SE), approximation bound +- {bound:.2e} "
      f"(eps {eps:.3e} on [0, {a.zmax:g}])")
print(f"  L_noise = (c1/S^2)/(8 N_tok) sum F: {est * Lf:.5e} +- {se * Lf:.1e} (SE) +- {bound * Lf:.1e} (approx)")
# Range-free bounds (no zmax): polynomials P(z) = sum_{j=0}^{J} c_j z^j with P >= F (upper) or P <= F (lower) for all
# z >= 0 give sum_i F(z_i) in [sum_j c_j Z_j] over the moment vector Z_0 = D, Z_j = zfac^j m_j (an LP on a log grid of
# z out to 1e4 x the z-weighted mean, the leading coefficient's sign fixed so the inequality holds as z -> inf, in scaled units u = z / zs).
from scipy.optimize import linprog  # noqa: E402

Zm = np.concatenate([[meta["D"]], Mz.mean(0)])
zs = Zm[2] / Zm[1] if J >= 2 else 1.0
grid = np.concatenate([[0.0], np.logspace(-6, 4, 4000)]) * zs     # beyond the grid: the sign of c_J (below)
Fg = grid ** 2 * nm.phi(grid)
lp = {}
for Jb in range(1, J + 1):
    U = np.vander(grid / zs, Jb + 1, increasing=True)
    w = Zm[:Jb + 1] / zs ** np.arange(Jb + 1)                 # sum_i u_i^j
    cs = 1.0 / np.abs(U).max(0)                               # column scaling: coefficients of u^j / max u^j
    Us, ws = U * cs, w * cs
    hi = linprog(ws, A_ub=-Us, b_ub=-Fg, bounds=[(None, None)] * Jb + [(0, None)], method="highs")
    lo = linprog(-ws, A_ub=Us, b_ub=Fg, bounds=[(None, None)] * Jb + [(None, 0)], method="highs")
    lp[Jb] = (float(-lo.fun) if lo.success else float("nan"), float(hi.fun) if hi.success else float("nan"))
    print(f"  range-free LP bound with moments 0..{Jb}: sum F in [{lp[Jb][0]:.4e}, {lp[Jb][1]:.4e}]  "
          f"L_noise in [{lp[Jb][0] * Lf:.4e}, {lp[Jb][1] * Lf:.4e}]")
print(f"  z-weighted mean z (sum z^2 / sum z) = {zs:.3f}")
json.dump({"metric": meta["metric"], "k": meta["k"], "n_probes": len(recs), "zmax": a.zmax, "J": J,
           "coef": c.tolist(), "eps": eps, "sum_F": est, "sum_F_se": se, "sum_F_bound": bound,
           "L_noise": est * Lf, "L_noise_se": se * Lf, "L_noise_bound": bound * Lf, "lp_bounds": lp,
           "z_weighted_mean": zs, "m": m_mean.tolist(), "m_se": m_se.tolist()},
          open(a.files[0].replace(".json", f"_trf_J{J}.json"), "w"), indent=1)
