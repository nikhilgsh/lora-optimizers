"""Where the per-side model puts a metric's noise difference: ΔL(t) of side_traj.py split by the polon relaxation
z_j^polon of each direction (bins), for th0.01 and th1e-08 vs polon.
# SPLIT: n/a, cached state only; selects nothing
"""
import math
import numpy as np
import torch
T, B = 9000, 0.9
eta = 1 - np.arange(T) / T
TS = (2000, 9000)
src = open("/mnt/home/nghosh/lora/results/floor_split/floor_check.py").read()
exec(src[src.index("def e_grid"):src.index("zs = np.array")])
ZG = np.logspace(-6, 5, 1101); EG = e_grid(ZG); NTOK = 23456
d = torch.load("/mnt/home/nghosh/lora/results/matched_states/fx_s4500_polon.pt", map_location="cpu", weights_only=False)
raw, meta = d["side_stats"]["raw"], d["meta"]; nu, et = float(meta["nu"]), float(meta["eta"])
edges = [0, 0.1, 1, 10, 100, np.inf]
acc = {}
for key, s in raw.items():
    tau = np.clip(s["tau"].double().numpy(), 0, None); r = s["r"]; s_p = s["s_p"]
    if not tau.sum() > 0 or not s_p > 0:
        continue
    cT = r / NTOK; K = 2 * (s_p * T / (2 * et)) / (cT * math.sqrt(nu))
    z = {}
    for m in ("polon", "th0.01", "th1e-08"):
        y = np.asarray(s["y"][m], dtype=np.float64)[: len(tau)]
        z[m] = np.clip(K * tau * y / math.sqrt(float((tau * y * y).sum())), ZG[0], ZG[-1])
    b = np.digitize(z["polon"], edges) - 1
    for m in ("th0.01", "th1e-08"):
        for t in TS:
            e1 = np.interp(np.log(z[m]), np.log(ZG), EG[t]); e0 = np.interp(np.log(z["polon"]), np.log(ZG), EG[t])
            for i in range(len(edges) - 1):
                acc[(m, t, i)] = acc.get((m, t, i), 0.0) + cT * float((e1 - e0)[b == i].sum())
        for i in range(len(edges) - 1):
            acc[("n", i)] = acc.get(("n", i), 0) + int((b == i).sum()) / 2
for m in ("th0.01", "th1e-08"):
    print(f"{m}: ΔL by polon-z bin (×1e-3), t = 2000 | 9000")
    for i in range(len(edges) - 1):
        print(f"   z∈[{edges[i]:g},{edges[i + 1]:g}) n={acc[('n', i)]:7.0f}: {acc[(m, 2000, i)] * 1e3:+9.3f} | {acc[(m, 9000, i)] * 1e3:+9.3f}")
