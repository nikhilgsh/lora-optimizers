"""Range of the final-step bulk noise L(T) = Σ_i e_{z_i}(T)/N_tok over ALL bulk densities that match the measured
cross-fit moments (count D_b, τ, μ2, μ3; theta_ladder_xf/m3_s4500_<metric>.json, probe means), by LP on a log z-grid
(z = zfac·λ, 1e-4 ≤ z ≤ recursion stability limit). Also L(5000), for the annealing check. If the [min, max] ranges of
two metrics overlap widely, the moments cannot rank them and θ needs the density.
# SPLIT: n/a, moments measured cross-fit on sets B, C, D (Q on A); selects nothing
"""
import json, glob, os
import numpy as np
from scipy.optimize import linprog
T, B = 9000, 0.9
eta = 1 - np.arange(T) / T
TS = (5000, 9000)
src = open("/mnt/home/nghosh/lora/results/floor_split/floor_check.py").read()
exec(src[src.index("def e_grid"):src.index("zs = np.array")])
ZG = np.logspace(-4, np.log10(1.2e5), 600)
EG = e_grid(ZG)
D = "/mnt/home/nghosh/lora/results/theta_ladder_xf"
for f in sorted(glob.glob(f"{D}/m3_s4500_*.json")):
    d = json.load(open(f)); m = os.path.basename(f)[9:-5]
    zf, N, Db = d["zfac"], d["ntok_step"], d["D"] - 20
    P = d["m3"]
    tau = np.mean([p["tau_D"] for p in P]); m2 = np.mean([p["mu2_CD"] for p in P]); m3 = np.mean([p["mu3_BCD"] for p in P])
    lam = ZG / zf
    A = np.vstack([np.ones_like(lam), lam, lam ** 2, lam ** 3])
    b = np.array([Db, tau, m2, m3])
    S = A / b[:, None]                     # scale rows to O(1)
    out = []
    for t in TS:
        c = EG[t] / N
        lo = linprog(c, A_eq=S, b_eq=np.ones(4), bounds=(0, None), method="highs")
        hi = linprog(-c, A_eq=S, b_eq=np.ones(4), bounds=(0, None), method="highs")
        out.append((lo.fun if lo.success else np.nan, -hi.fun if hi.success else np.nan))
    print(f"{m:9s} τ {tau:.4e} μ2 {m2:.3e} μ3 {m3:.3e} | L(5000) ∈ [{out[0][0]:.3e}, {out[0][1]:.3e}] | "
          f"L(9000) ∈ [{out[1][0]:.3e}, {out[1][1]:.3e}]")
