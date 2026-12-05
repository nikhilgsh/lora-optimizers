"""Readout for scripts/toy/toy.py frozenA_cpu (formerly sstar_toy.py): per rank and checkpoint T, best eta, S̄* (vertex in log S̄ of the raw loss) and the same
for the EMA loss L(w̄) (noise removed), and the noise term L - L(w̄) at the raw optimum.
Usage: python scripts/toy/sstar_toy_readout.py results/toy/sstar_toy_r16.json results/toy/sstar_toy_r128.json"""
import json, sys
import numpy as np


def vertex(x, y):
    i = int(np.argmin(y))
    if i in (0, len(y) - 1):
        return float("nan"), i
    c = np.polyfit(np.log(x[i - 1:i + 2]), y[i - 1:i + 2], 2)
    return (float(np.exp(-c[1] / (2 * c[0]))) if c[0] > 0 else float("nan")), i


runs = [r for f in sys.argv[1:] for r in json.load(open(f))["runs"]]
res = {}
for rank in sorted({r["r"] for r in runs}):
    R = sorted([r for r in runs if r["r"] == rank], key=lambda r: r["eta"])
    for T in sorted({int(t) for t in R[0]["rec"]}, key=int):
        S = np.array([r["rec"][str(T)]["Sbar"] for r in R]); L = np.array([r["rec"][str(T)]["L"] for r in R])
        Le = np.array([r["rec"][str(T)]["L_ema"] for r in R])
        s, i = vertex(S, L); se, ie = vertex(S, Le)
        res.setdefault(T, {})[rank] = (s, R[i]["eta"], se, R[ie]["eta"], L[i] - Le[i], L[i], R[0]["floor"])
for T, d in res.items():
    print(f"T={T}: " + " | ".join(f"r{k}: eta*={v[1]:g} S*={v[0]:.4g} (ema eta*={v[3]:g} S*_ema={v[2]:.4g}) L*={v[5]:.4f} noise@opt={v[4]:.4f} floor={v[6] if v[6] is None else round(v[6], 3)}" for k, v in d.items()))
    ks = sorted(d)
    if len(ks) == 2:
        print(f"      ratio S* {d[ks[1]][0] / d[ks[0]][0]:.2f}  eta* {d[ks[1]][1] / d[ks[0]][1]:.2f}  S*_ema {d[ks[1]][2] / d[ks[0]][2]:.2f}")
