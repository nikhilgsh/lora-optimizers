"""Tables for results/toy_short_horizon/{map,momentum}.json (scripts/diag/toy_short_horizon.py)."""
import json
import math
import sys

import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "results/toy_short_horizon"
mp = json.load(open(f"{D}/map.json"))
cells = {(c["mu"], c["B"], c["T"], c["p"]): c for c in mp["cells"]}
try:
    mo = json.load(open(f"{D}/momentum.json"))
    for c in mo["cells"]:
        cells[(c["mu"], c["B"], c["T"], c["p"])] = c
except FileNotFoundError:
    mo = None
lam = mp["bin_lam"]


def ratio(mu, B, T):
    a, b = cells.get((mu, B, T, 0.0)), cells.get((mu, B, T, 0.5))
    return None if a is None or b is None else (b["loss"]/a["loss"], a, b)


print("# 1. tuned loss, mu=0.9 (p=0 / p=1/2), penalty R = L(p=1/2)/L(p=0); * = lr optimum at grid edge")
Bs, Ts = mp["Bs"], sorted({c["T"] for c in mp["cells"]})
print("B\\T   " + "".join(f"{T:>26}" for T in Ts))
X, Y = [], []
for B in Bs:
    line = f"{B:<5} "
    for T in Ts:
        r = ratio(0.9, B, T)
        if r is None:
            line += f"{'-':>26}"
            continue
        R, a, b = r
        fl = ("*" if not a["bracketed"] else " ") + ("*" if not b["bracketed"] else " ")
        line += f"  {a['loss']:.4f}/{b['loss']:.4f} R={R:.3f}{fl}"
        if a["bracketed"] and b["bracketed"]:
            X.append([1, math.log(T), math.log(B)])
            Y.append(math.log(R))
    print(line)
X, Y = np.array(X), np.array(Y)
coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
res = Y - X @ coef
print(f"fit log R = {coef[0]:.3f} + {coef[1]:.3f} log T + {coef[2]:.3f} log B   (n={len(Y)}, rms resid {np.sqrt((res**2).mean()):.3f})")
for name, cols in (("T only", [0, 1]), ("B only", [0, 2])):
    c2, *_ = np.linalg.lstsq(X[:, cols], Y, rcond=None)
    r2 = Y - X[:, cols] @ c2
    print(f"  {name}: rms resid {np.sqrt((r2**2).mean()):.3f}")
Xn = np.stack([X[:, 0], X[:, 1] + X[:, 2]], 1)
c3, *_ = np.linalg.lstsq(Xn, Y, rcond=None)
print(f"  N=B*T only: rms resid {np.sqrt(((Y - Xn @ c3)**2).mean()):.3f}")
print("loss SE (seed) typical:", np.median([c["loss_se"] for c in mp["cells"]]))

print("\n# tuned eta (p=0 / p=1/2), mu=0.9")
for B in Bs:
    print(f"{B:<5} " + "".join(f"  T={T}: {cells[(0.9,B,T,0.0)]['eta']:.3g}/{cells[(0.9,B,T,0.5)]['eta']:.3g}"
                              for T in Ts if (0.9, B, T, 0.0) in cells))

print("\n# 2. per-decile final loss at tuned lr (decile 0 = flattest; lambda per decile below)")
print("lambda: " + " ".join(f"{x:.2e}" for x in lam))
for (B, T) in ((128, 1024), (128, 4096), (8, 1024), (512, 256), (8, 16384)):
    if (0.9, B, T, 0.0) not in cells:
        continue
    a, b = cells[(0.9, B, T, 0.0)], cells[(0.9, B, T, 0.5)]
    print(f"B={B} T={T}  total p0 {a['loss']:.4f}  p1/2 {b['loss']:.4f}")
    for nm in ("final_bias", "final_fluct"):
        print(f"  {nm[6:]:<6} p0   " + " ".join(f"{x:8.4f}" for x in a[nm]) + f"   sum {sum(a[nm]):.4f}")
        print(f"  {nm[6:]:<6} p1/2 " + " ".join(f"{x:8.4f}" for x in b[nm]) + f"   sum {sum(b[nm]):.4f}")
    d = [bb + bf - ab - af for ab, af, bb, bf in zip(a["final_bias"], a["final_fluct"], b["final_bias"], b["final_fluct"])]
    print("  diff (p1/2 - p0) " + " ".join(f"{x:+8.4f}" for x in d))

if mo is not None:
    print("\n# 3. momentum ablation: R = L(p=1/2)/L(p=0) (om = mu); * = grid edge")
    for mu in (0.0, 0.5, 0.9):
        print(f"mu={mu}: " + "  ".join(
            f"B={B},T={T}: R={ratio(mu,B,T)[0]:.3f}{'' if ratio(mu,B,T)[1]['bracketed'] and ratio(mu,B,T)[2]['bracketed'] else '*'}"
            for B in Bs for T in (256, 1024, 4096) if ratio(mu, B, T) is not None))

print("\n# 4. trajectories at tuned lr, mu=0.9, B=128: gap (p1/2 - p0) per decile, bias | fluct, and median a_eff")
for T in (1024, 4096):
    a, b = cells[(0.9, 128, T, 0.0)], cells[(0.9, 128, T, 0.5)]
    for fr in (0.25, 0.5, 0.75, 0.9, 1.0):
        i = min(range(len(a["traj"])), key=lambda k: abs(a["traj"][k]["t"] - fr*T))
        ta, tb = a["traj"][i], b["traj"][i]
        gb = [x - y for x, y in zip(tb["bias"], ta["bias"])]
        gf = [x - y for x, y in zip(tb["fluct"], ta["fluct"])]
        line = f"T={T} t/T={ta['t']/T:.2f} total p0 {sum(ta['bias'])+sum(ta['fluct']):.4f} p1/2 {sum(tb['bias'])+sum(tb['fluct']):.4f} | bias gap " + \
            " ".join(f"{x:+.4f}" for x in gb) + " | fluct gap " + " ".join(f"{x:+.4f}" for x in gf)
        print(line)
        if ta["a_eff"] is not None:
            print("      a_eff p0   " + " ".join(f"{x:.2e}" for x in ta["a_eff"]))
            print("      a_eff p1/2 " + " ".join(f"{x:.2e}" for x in tb["a_eff"]))
