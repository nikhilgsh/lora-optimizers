"""Power-law model of the rank dependence of the best merged step size (docs/notes/sstar_rank_invariance.md).

Model, with S the merged step size and r the rank:
    Lbar(S, r) = L0(r) + cL * r^beta  * S^(-kappa)     eval loss on the mean path (one free L0 per rank)
    F(S, r)    =         cF * r^alpha * S^nu           floor, F = L - Lbar
    L = Lbar + F is minimised at
    S*(r) = (kappa cL r^beta / (nu cF r^alpha))^(1/(kappa+nu)),  so  S* ∝ r^((beta-alpha)/(kappa+nu)).

Data (paths relative to the repo root, or to `root`):
  observed S*  : results/frob_step/r{r}_S{S}.log, Llama-3.2-1B, S held constant, eval loss at step 2000;
                 S* is the vertex of a parabola in ln S through the five step sizes of each rank.
  llama parts  : results/frob_ema, results/frob_ema_l40s, running average of the weights (coefficient 0.99) at step 2000.
  qwen parts   : results/real_river/central_flow_arms.json key s_dependence, drained loss (500 steps at lr/10).
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
from scipy.optimize import least_squares


def _events(path):
    ev, em = {}, {}
    for line in open(path):
        if not line.startswith("{"):
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("event") == "eval":
            ev[e["step"]] = e["eval_loss"]
        elif e.get("event") == "ema_eval":
            em[(e["step"], round(float(e["beta"]), 6))] = (e["eval_loss_ema"], e["eval_loss"])
    return ev, em


def _runs(d):
    for p in sorted(glob.glob(os.path.join(d, "r*_S*.log"))):
        m = re.match(r"r(\d+)_S([0-9.]+)\.log", os.path.basename(p))
        yield int(m.group(1)), float(m.group(2)), p


def observed_grid(root=".", step=2000):
    """{rank: (S array, final eval loss array)} of the constant-S grid."""
    out = {}
    for r, s, p in _runs(os.path.join(root, "results/frob_step")):
        ev, _ = _events(p)
        if step in ev:
            out.setdefault(r, []).append((s, ev[step]))
    return {r: tuple(np.array(x) for x in zip(*sorted(v))) for r, v in sorted(out.items())}


def parabola_sstar(S, L):
    """Vertex of L = c0 + c1 ln S + c2 (ln S)^2, and the coefficients."""
    c2, c1, c0 = np.polyfit(np.log(S), L, 2)
    return float(np.exp(-c1 / (2 * c2))), (c2, c1, c0)


def llama_parts(root=".", step=2000, ema=0.99):
    """Rows (rank, S, Lbar, F). r16 at S=0.036 exists on two GPU types; the L40S row (the r16 series) is kept."""
    seen = {}
    for d in ("results/frob_ema", "results/frob_ema_l40s"):
        for r, s, p in _runs(os.path.join(root, d)):
            _, em = _events(p)
            if (step, round(ema, 6)) in em:
                lb, l = em[(step, round(ema, 6))]
                seen[(r, s)] = (r, s, lb, l - lb)
    return sorted(seen.values())


def qwen_parts(root=".", ranks=(16, 32, 64, 128)):
    out = []
    for e in json.load(open(os.path.join(root, "results/real_river/central_flow_arms.json")))["s_dependence"]:
        if e["rank"] in ranks:
            out += [(e["rank"], s, lb, f) for s, lb, f in zip(e["S"], e["L_drained"], e["F"])]
    return out


def fit(rows):
    """Shared-exponent fit of (1) plus free exponents per rank. Returns a dict (all floats / int keys)."""
    R = np.array([x[0] for x in rows], float); S = np.array([x[1] for x in rows])
    Lb = np.array([x[2] for x in rows]); F = np.array([x[3] for x in rows])
    lr, ls = np.log(R), np.log(S)
    X = np.c_[np.ones_like(lr), lr, ls]
    lncF, alpha, nu = np.linalg.lstsq(X, np.log(F), rcond=None)[0]
    ranks = sorted({int(x) for x in R}); idx = np.array([ranks.index(int(r)) for r in R])

    def model(p):
        return p[:len(ranks)][idx] + np.exp(p[-3] + p[-2] * lr - p[-1] * ls)
    p0 = np.r_[[Lb[R == r].min() - 0.01 for r in ranks], np.log(1e-5), 0.0, 1.0]
    sol = least_squares(lambda p: model(p) - Lb, p0)
    L0 = {r: float(sol.x[i]) for i, r in enumerate(ranks)}
    lncL, beta, kappa = (float(x) for x in sol.x[-3:])
    resF = np.log(F) - X @ np.array([lncF, alpha, nu]); resL = model(sol.x) - Lb
    sstar = {r: float(np.exp((np.log(kappa) + lncL + beta * np.log(r) - np.log(nu) - lncF - alpha * np.log(r)) / (kappa + nu)))
             for r in ranks}
    per_rank = {}
    for r in ranks:
        m = R == r
        sr = least_squares(lambda p: p[0] + np.exp(p[1] - p[2] * ls[m]) - Lb[m], [Lb[m].min() - 0.01, np.log(1e-5), 1.0])
        per_rank[r] = dict(nu=float(np.polyfit(ls[m], np.log(F[m]), 1)[0]), kappa=float(sr.x[2]))
    return dict(rows=[list(map(float, x)) for x in rows], lncF=float(lncF), alpha=float(alpha), nu=float(nu),
                lncL=lncL, beta=beta, kappa=kappa, L0=L0, exponent=float((beta - alpha) / (kappa + nu)), sstar=sstar,
                rms_lnF=float(np.sqrt((resF ** 2).mean())), rms_Lbar=float(np.sqrt((resL ** 2).mean())), n=len(rows),
                per_rank=per_rank)
