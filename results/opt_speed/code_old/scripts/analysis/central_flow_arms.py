"""Scaling in rank of the two arms of the loss-vs-step-size curve, split by the central-flow picture
(docs/notes/sstar_rank_invariance.md). Qwen2.5-0.5B drain sweep, two learning rates per rank.

Inputs
  scripts/analysis/tangent_noise_table.drain_runs()   per run: S (mean merged step over steps 1000-2000, median over
                                                       layers), eval loss at step 2000 and after the 500-step drain
  results/real_river/river_valley_5rank.json           at the drained lower-rate adapter of each rank:
      D = BA(step 2000) - BA(drained), lower rate          (jitter)
      P = BA(drained, upper rate) - BA(drained, lower)     (progress)
      norm, second difference k_f0.5 and loss change L_full along each (24 eval batches)

Per rank (lower-rate run for the floor arm):
  F       = L(step 2000) - L(drained)                    floor
  n       = ||D||^2 / (n_mat S^2)                         squared jitter in units of one step's squared length, summed
                                                          over the n_mat adapted matrices
  lam     = 2 F / ||D||^2                                 curvature along the jitter (definition: F = lam ||D||^2 / 2)
  k_D     = second difference of the loss along D         direct curvature along D
  dist    = ||P|| / (sqrt(n_mat) S ln(S_hi / S_lo))       distance between drained weights per unit ln S, in step lengths
  slope   = -L_full(P) / ||P||                            loss drop along P per unit distance
  beta    = -L_full(P) / ln(S_hi / S_lo)                  gain per unit ln S  ( = slope * dist * sqrt(n_mat) * S )
Exponents are least-squares slopes of ln(quantity) against ln(rank) over --fit_ranks.

Usage: python scripts/analysis/central_flow_arms.py [--n_mat 168] [--fit_ranks 16,32,64,128]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling analysis script, not an installed package
from tangent_noise_table import drain_runs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--river", default="results/real_river/river_valley_5rank.json")
    ap.add_argument("--n_mat", type=int, default=168, help="adapted weight matrices (Qwen2.5-0.5B all-linear: 24 x 7)")
    ap.add_argument("--fit_ranks", default="16,32,64,128", help="ranks whose lower-rate S agree (r256 ran at a smaller S)")
    ap.add_argument("--out", default="results/real_river/central_flow_arms.json")
    a = ap.parse_args()
    river = json.load(open(a.river)); runs = drain_runs()
    rows = []
    for rk in sorted({k[0] for k in runs}):
        lo, hi = sorted((v for k, v in runs.items() if k[0] == rk), key=lambda v: v["lr"])[:2]
        D, P = river[str(rk)]["D"], river[str(rk)]["P"]
        dl = math.log(hi["S"] / lo["S"]); F = lo["L_pre"] - lo["L_drained"]
        rows.append(dict(rank=rk, S=lo["S"], F=F, n=D["norm"] ** 2 / (a.n_mat * lo["S"] ** 2), lam=2 * F / D["norm"] ** 2,
                         k_D=D["k_f0.5"], dist=P["norm"] / (math.sqrt(a.n_mat) * lo["S"] * dl),
                         slope=-P["L_full"] / P["norm"], beta=-P["L_full"] / dl, beta_logs=(lo["L_drained"] - hi["L_drained"]) / dl))
    keys = ("S", "F", "n", "lam", "k_D", "dist", "slope", "beta", "beta_logs")
    print("rank " + " ".join(f"{k:>10s}" for k in keys))
    for r in rows:
        print(f"{r['rank']:4d} " + " ".join(f"{r[k]:10.3g}" for k in keys))
    fit = [int(x) for x in a.fit_ranks.split(",")]
    sub = [r for r in rows if r["rank"] in fit]; x = np.log([r["rank"] for r in sub])
    expo = {}
    for k in keys:
        y = np.log([r[k] for r in sub]); c = np.polyfit(x, y, 1)
        res = y - np.polyval(c, x); se = math.sqrt((res ** 2).sum() / max(len(x) - 2, 1) / ((x - x.mean()) ** 2).sum())
        expo[k] = (float(c[0]), se)
    print(f"exponent in rank over r{fit[0]}..r{fit[-1]} (+- standard error of the straight-line fit):")
    print("     " + " ".join(f"{expo[k][0]:+10.2f}" for k in keys))
    print("     " + " ".join(f"{expo[k][1]:10.2f}" for k in keys))
    # Exponents in S, for ranks with three step sizes: nu = dlnF/dlnS on each interval (floor side), and the gain
    # beta = -dL_drained/dlnS on each interval with gamma = dln(beta)/dlnS between the interval midpoints (gain side).
    sdep = []
    for rk in sorted({k[0] for k in runs}):
        rs = sorted((v for k, v in runs.items() if k[0] == rk), key=lambda v: v["lr"])
        if len(rs) < 3:
            continue
        S = [v["S"] for v in rs]; F = [v["L_pre"] - v["L_drained"] for v in rs]; Ld = [v["L_drained"] for v in rs]
        nu = [math.log(F[i + 1] / F[i]) / math.log(S[i + 1] / S[i]) for i in range(2)]
        be = [-(Ld[i + 1] - Ld[i]) / math.log(S[i + 1] / S[i]) for i in range(2)]
        gam = math.log(be[1] / be[0]) / math.log(math.sqrt(S[1] * S[2]) / math.sqrt(S[0] * S[1])) if min(be) > 0 else float("nan")
        sdep.append(dict(rank=rk, S=S, F=F, L_drained=Ld, nu=nu, beta=be, gamma=gam))
        print(f"r{rk:<4d} S {S[0]:.4f} {S[1]:.4f} {S[2]:.4f}   F {F[0]:.5f} {F[1]:.5f} {F[2]:.5f}   nu {nu[0]:.2f} {nu[1]:.2f}   "
              f"L_drained {Ld[0]:.4f} {Ld[1]:.4f} {Ld[2]:.4f}   beta {be[0]:.4f} {be[1]:.4f}   gamma {gam:+.2f}")
    json.dump(dict(args=vars(a), s_dependence=sdep, rows=rows, exponents={k: dict(value=v[0], se=v[1]) for k, v in expo.items()}), open(a.out, "w"), indent=1)
    print(f"CENTRAL_FLOW_ARMS_OK {a.out}")


if __name__ == "__main__":
    main()
