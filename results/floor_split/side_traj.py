"""Per-side noise loss trajectory of each metric stored in matched_states/fx_s4500_polon.pt (deployed gains y_j along
the eigenvectors of the side's raw T), spectrum held at s4500 over the run.
  z_j = K τ_j y_j / √(Σ_k τ_k y_k²),  K = 2 S/(c_T √ν),  S = s_p T/(2η)     (theta_derivation.md Prop. 4, χ = 1)
  L_side(t) = (r/N_tok) Σ_j e_{z_j}(t)                                      (e_z: bulk_spread/m3fit.py recursion;
                                                                             e_z(T) = z²φ(z)/(6T), checked at z = 30)
ΔL(t) = Σ_sides [L_side(metric) − L_side(polon)], own-side Fisher price and drain. The whole-network value is about 3×
the per-side one at the endpoints (side_noise_rank.log); no factor applied here.
# SPLIT: n/a, cached state only; selects nothing
"""
import math
import numpy as np
import torch
T, B = 9000, 0.9
eta = 1 - np.arange(T) / T
TS = (2000, 4500, 7000, 9000)
src = open("/mnt/home/nghosh/lora/results/floor_split/floor_check.py").read()
exec(src[src.index("def e_grid"):src.index("zs = np.array")])
ZG = np.logspace(-6, 5, 1101)
EG = e_grid(ZG)
NTOK = 23456
d = torch.load("/mnt/home/nghosh/lora/results/matched_states/fx_s4500_polon.pt", map_location="cpu", weights_only=False)
raw, meta = d["side_stats"]["raw"], d["meta"]
nu, et = float(meta["nu"]), float(meta["eta"])
keys = None
tot = {}
zstat = {}
for key, s in raw.items():
    tau = np.clip(s["tau"].double().numpy(), 0.0, None); r = s["r"]; s_p = s["s_p"]
    if not tau.sum() > 0 or not s_p > 0:
        continue
    cT = r / NTOK
    K = 2 * (s_p * T / (2 * et)) / (cT * math.sqrt(nu))
    keys = keys or list(s["y"].keys())
    for m in keys:
        y = np.asarray(s["y"][m], dtype=np.float64)[: len(tau)]
        z = K * tau * y / math.sqrt(float((tau * y * y).sum()))
        z = np.clip(z, ZG[0], ZG[-1])
        for t in TS:
            tot[(m, t)] = tot.get((m, t), 0.0) + cT * float(np.interp(np.log(z), np.log(ZG), EG[t]).sum())
        zstat.setdefault(m, []).append(np.median(z))
print(f"{len(raw)} sides, η = {et}, ν = {nu:.4f}; per-side noise loss (nats), ΔL vs polon at t = {TS}")
for m in keys:
    print(f"  {m:8s} median z {np.median(zstat[m]):9.3g} | L(9000) {tot[(m, 9000)]:.3e} | ΔL " +
          " ".join(f"{(tot[(m, t)] - tot[('polon', t)]) * 1e3:+8.3f}e-3" for t in TS))
