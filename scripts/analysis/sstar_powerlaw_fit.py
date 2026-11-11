"""Power-law model of the two parts of the loss, fitted to measured mean-path loss and floor
(docs/notes/sstar_rank_invariance.md).

Model, with S the merged step size and r the rank:
    Lbar(S, r) = L0(r) + cL * r^beta  * S^(-kappa)     loss on the mean path (one free L0 per rank)
    F(S, r)    =         cF * r^alpha * S^nu           floor
    L = Lbar + F  is minimised at
    S*(r) = (kappa cL r^beta / (nu cF r^alpha))^(1/(kappa+nu)),   so   S* ∝ r^((beta-alpha)/(kappa+nu)).

F is fitted by least squares on ln F (plane in ln r, ln S); Lbar by nonlinear least squares on Lbar itself.
Also fitted per rank (free kappa, nu at each rank) to test whether the exponents are shared.

Data
  llama: results/frob_ema, results/frob_ema_l40s  (constant S; Lbar = averaged weights, coefficient 0.99, step 2000)
  qwen : results/real_river/central_flow_arms.json, key s_dependence  (fixed learning rate; Lbar = drained loss)

Usage: python scripts/analysis/sstar_powerlaw_fit.py [--ranks_qwen 16,32,64,128] --out results/real_river/sstar_powerlaw_fit.json
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling analysis script, not an installed package
from frob_ema_arms import read  # noqa: E402

LLAMA_SSTAR = {16: 0.038, 32: 0.036, 64: 0.035, 128: 0.033, 256: 0.033}   # parabola minima of L, CF §12.1


def llama_data(dirs, step=2000, ema=0.99):
    rows = []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "r*_S*.log"))):
            m = re.match(r"r(\d+)_S([0-9.]+)\.log", os.path.basename(p))
            _, em = read(p)
            if (step, round(ema, 6)) in em:
                lb, l = em[(step, round(ema, 6))]
                rows.append((int(m.group(1)), float(m.group(2)), lb, l - lb))
    seen = {}
    for r, s, lb, f in rows:          # r16 S=0.036 exists on both hardware types: keep the L40S row (r16 series)
        seen[(r, s)] = (r, s, lb, f)
    return sorted(seen.values())


def qwen_data(path, ranks):
    out = []
    for e in json.load(open(path))["s_dependence"]:
        if e["rank"] in ranks:
            out += [(e["rank"], s, lb, f) for s, lb, f in zip(e["S"], e["L_drained"], e["F"])]
    return out


def fit(rows):
    R = np.array([x[0] for x in rows], float); S = np.array([x[1] for x in rows]); Lb = np.array([x[2] for x in rows]); F = np.array([x[3] for x in rows])
    lr, ls = np.log(R), np.log(S)
    X = np.c_[np.ones_like(lr), lr, ls]; cf = np.linalg.lstsq(X, np.log(F), rcond=None)[0]
    lncF, alpha, nu = cf; resF = np.log(F) - X @ cf
    ranks = sorted({int(x) for x in R}); idx = np.array([ranks.index(int(r)) for r in R])

    def model(p):
        L0 = p[:len(ranks)]; lncL, beta, kappa = p[len(ranks):]
        return L0[idx] + np.exp(lncL + beta * lr - kappa * ls)
    p0 = np.r_[[Lb[R == r].min() - 0.01 for r in ranks], np.log(1e-5), 0.0, 1.0]
    sol = least_squares(lambda p: model(p) - Lb, p0)
    lncL, beta, kappa = sol.x[len(ranks):]; resL = model(sol.x) - Lb
    expo = (beta - alpha) / (kappa + nu)
    sstar = {r: float(np.exp((np.log(kappa) + lncL + beta * np.log(r) - np.log(nu) - lncF - alpha * np.log(r)) / (kappa + nu))) for r in ranks}
    per_rank = {}
    for r in ranks:                    # free exponents per rank: nu from two-or-more points, kappa from three Lbar points
        m = R == r
        nur = np.polyfit(ls[m], np.log(F[m]), 1)[0]
        sr = least_squares(lambda p: p[0] + np.exp(p[1] - p[2] * ls[m]) - Lb[m], [Lb[m].min() - 0.01, np.log(1e-5), 1.0])
        per_rank[r] = dict(nu=float(nur), kappa=float(sr.x[2]))
    return dict(alpha=float(alpha), nu=float(nu), beta=float(beta), kappa=float(kappa), exponent=float(expo), sstar=sstar,
                rms_lnF=float(np.sqrt((resF ** 2).mean())), rms_Lbar=float(np.sqrt((resL ** 2).mean())), n=len(rows), per_rank=per_rank)


def report(name, res, measured=None):
    print(f"== {name}  ({res['n']} points)")
    print(f"   F    = cF r^alpha S^nu:          alpha {res['alpha']:+.3f}   nu {res['nu']:.3f}   rms residual of ln F {res['rms_lnF']:.3f}")
    print(f"   Lbar = L0(r) + cL r^beta S^-kappa: beta {res['beta']:+.3f}   kappa {res['kappa']:.3f}   rms residual {res['rms_Lbar']:.5f}")
    print(f"   S* ∝ r^((beta-alpha)/(kappa+nu)) = r^{res['exponent']:+.3f}")
    print("   per rank (free exponents):  " + "  ".join(f"r{r}: nu {v['nu']:.2f} kappa {v['kappa']:.2f}" for r, v in res["per_rank"].items()))
    print("   S* from the model:  " + "  ".join(f"r{r} {s:.4f}" for r, s in res["sstar"].items()))
    if measured:
        print("   S* measured:        " + "  ".join(f"r{r} {s:.4f}" for r, s in measured.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama_dirs", nargs="+", default=["results/frob_ema", "results/frob_ema_l40s"])
    ap.add_argument("--qwen", default="results/real_river/central_flow_arms.json")
    ap.add_argument("--ranks_qwen", default="16,32,64,128")
    ap.add_argument("--out", default="results/real_river/sstar_powerlaw_fit.json")
    a = ap.parse_args()
    out = {}
    out["llama"] = fit(llama_data(a.llama_dirs)); report("Llama-3.2-1B", out["llama"], LLAMA_SSTAR)
    out["qwen"] = fit(qwen_data(a.qwen, [int(x) for x in a.ranks_qwen.split(",")])); report("Qwen2.5-0.5B", out["qwen"])
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"SSTAR_POWERLAW_FIT_OK {a.out}")


if __name__ == "__main__":
    main()
