"""Llama chain of docs/notes/sstar_rank_invariance.md (3)-(5) with drained floors (§1, §7).

Inputs:
  results/frob_drain/r{16,256}.log          2000 steps at S = 0.036, then 500 steps at S/10 (eval every 250)
  results/frob_drain/r{16,256}_S0.051.log   same at S = 0.051; nu at the end ranks is taken from the two drained floors
  results/assumption_tests/llama_S0.036/r{r}_ema_synbuf.json   N and m at the averaged weights
  grid results/frob_ema{,_l40s}/ via lora_playground.sstar_powerlaw  (averaged-weight floors, total eval loss)
Prints:
  drained floor F = L(2000) - L(2500), R3 = F / ((S/4) N), tail ratio d2/d1 of the two 250-step drain halves;
  nu per rank (F_ema proportional to S^nu over the three grid step sizes) and F_ema / F_drained;
  the mean-path slope implied by the optimum identity  -dLbar/dlnS = nu F - dL/dlnS  (dL/dlnS from the per-rank
  parabola of the total loss), lambda = slope / m, and the rank exponents of c = R3, nu, lambda and m/N.
Usage: python scripts/analysis/llama_floor_chain.py
"""
import json
import os

import numpy as np

from lora_playground import sstar_powerlaw as sp

S0 = 0.036
ENDS = (16, 256)


def evals(path):
    return {e["step"]: e["eval_loss"] for e in map(json.loads, (l for l in open(path) if '"event": "eval"' in l))}


def synbuf(r):
    return json.load(open(f"results/assumption_tests/llama_S0.036/r{r}_ema_synbuf.json"))["summary"]


def exponent(ranks, vals):
    return float(np.polyfit(np.log(ranks), np.log(vals), 1)[0])


def main():
    ema = {}
    for r, S, lb, F in sp.llama_parts():
        ema.setdefault(r, {})[round(S, 4)] = F
    ranks = sorted(ema)
    nu = {r: float(np.polyfit(np.log(sorted(ema[r])), np.log([ema[r][s] for s in sorted(ema[r])]), 1)[0]) for r in ranks}
    grid = sp.observed_grid()

    nu_ema = dict(nu)
    for r in ENDS:                                # drained nu from the two drained floors where both exist
        p = f"results/frob_drain/r{r}_S0.051.log"
        if os.path.exists(p) and 2500 in evals(p):
            e0, e1 = evals(f"results/frob_drain/r{r}.log"), evals(p)
            nu[r] = float(np.log((e1[2000] - e1[2500]) / (e0[2000] - e0[2500])) / np.log(0.051 / S0))
            print(f"r{r}: drained nu {nu[r]:.3f} (averaged-weight {nu_ema[r]:.3f}), averaged-weight over drained floor at "
                  f"S=0.051 {ema[r][0.051] / (e1[2000] - e1[2500]):.3f}")
    F, R3, slope, lam, mN = {}, {}, {}, {}, {}
    print("rank   F_drained   R3     d2/d1   F_ema/F_drained   nu     -dLbar/dlnS   lambda")
    for r in ENDS:
        ev = evals(f"results/frob_drain/r{r}.log")
        d1, d2 = ev[2000] - ev[2250], ev[2250] - ev[2500]
        F[r] = ev[2000] - ev[2500]
        s = synbuf(r)
        R3[r] = F[r] / (S0 / 4 * s["syn_N"])
        S, L = map(np.array, grid[r]); c2, c1, _ = np.polyfit(np.log(S), L, 2)
        slope[r] = nu[r] * F[r] - (c1 + 2 * c2 * np.log(S0))
        lam[r] = slope[r] / s["syn_m_split"]
        mN[r] = s["syn_m_split_over_N"]
        print(f"r{r:<4}  {F[r]:.5f}   {R3[r]:.3f}   {d2 / d1:.3f}   {ema[r][S0] / F[r]:.3f}            "
              f"{nu[r]:.3f}  {slope[r]:.5f}      {lam[r]:.3f}")
    print("nu by rank: " + "  ".join(f"r{r} {nu[r]:.3f}" for r in ranks))
    e = {k: exponent(ENDS, [d[r] for r in ENDS]) for k, d in (("c", R3), ("lambda", lam), ("m/N", mN), ("F", F))}
    e["nu"] = exponent(ENDS, [nu[r] for r in ENDS])
    rho = e["m/N"] + e["lambda"] - e["c"] - e["nu"]
    kn = 2.92                                     # kappa + nu of the fit of (1), §7
    print("rank exponents (r16-r256): " + "  ".join(f"{k} {v:+.3f}" for k, v in e.items()))
    print(f"chain: S* exponent = (e(m/N) + e(lambda) - e(c) - e(nu)) / (kappa+nu) = {rho:+.3f} / {kn} = {rho / kn:+.3f}"
          f"   (N in place of F: {e['m/N'] / kn:+.3f})")


if __name__ == "__main__":
    main()
