"""Ansatz check S* = sqrt(beta / 2q) on drain runs: progress P(S) = loss after drain, floor F(S) = loss(T) - P(S).
beta = -dP/dlog S and q = F/S^2, both taken over the rates within +-k grid points of the measured optimum.
Usage: python scripts/toy/fan/ansatz_check.py results/toy/drain/V7_xa1.0_s1 ...  (prefix without _r{16,256}.json)"""
import json, sys, numpy as np
sys.path.insert(0, "scripts/toy")  # bootstrap: toy helper module is a script, not an installed package
from lora_playground.toy.analysis import vertex
K = 2
for pre in sys.argv[1:]:
    res = {}
    for r in ("16", "256"):
        v = json.load(open(f"{pre}_r{r}.json"))["res"][r]
        S, L, P = np.array(v["Sbar"]), np.array(v["loss"]), np.array(v["drained"]); F = L - P
        i = int(np.nanargmin(np.where(np.isfinite(L), L, np.inf))); w = slice(max(0, i - K), i + K + 1)
        beta = -np.polyfit(np.log(S[w]), P[w], 1)[0]; q = np.median(F[w] / S[w] ** 2)
        res[r] = dict(Smeas=vertex(S, L, i)[0], Spred=np.sqrt(beta / (2 * q)) if beta > 0 else np.nan, beta=beta, q=q,
                      Ffrac=float(F[i] / L[i]))
    a, b = res["16"], res["256"]
    print(f"{pre.split('/')[-1]:14s} S* meas r16 {a['Smeas']:.3f} r256 {b['Smeas']:.3f} ratio {b['Smeas']/a['Smeas']:.2f} | "
          f"pred r16 {a['Spred']:.3f} r256 {b['Spred']:.3f} ratio {b['Spred']/a['Spred']:.2f} | "
          f"beta r256/r16 {b['beta']/a['beta']:.2f}  q r256/r16 {b['q']/a['q']:.2f} | floor share at S* {a['Ffrac']:.2f}/{b['Ffrac']:.2f}")
