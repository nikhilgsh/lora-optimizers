"""Repair check on link_L4: z_rep,j = ω_s · 2 y_j κ_j S (y from norm (N), κ = τ/(c_T ρ_s) own-side), ω_s = √(diag share
of the side's linearized noise step) = tr(R C_r)/√(tr C_r tr(R C_r R)) under Kronecker. Per side and τ/θ₀ band:
z_meas/z_rep, with ω from the linearization (lin) and from the real step (real)."""
import json, numpy as np
D = "/mnt/home/nghosh/lora/results/link_L4"
BANDS = [(0.05, 0.3), (0.3, 0.8), (0.8, 1.25), (1.25, 3), (3, 9), (9, 30), (30, 1e9)]
out = {b: {"lin": [], "real": [], "none": [], "zrep": []} for b in BANDS}
pers = []
for part in ("attn", "mlp"):
    meta = json.load(open(f"{D}/{part}.json")); arr = np.load(f"{D}/{part}.npz")
    cT, eta, nu = meta["c_T"], meta["eta"], meta["nu"]
    for k, v in meta["per_side"].items():
        A = {f: arr[f"{k}_{f}"] for f in ("tau", "XZ", "ZZ", "LZ", "LL", "XX")}
        tp = np.clip(A["tau"], 0, None); th = v["theta0"]
        rho = v["rho_inband"] if np.isfinite(v["rho_inband"]) else 1.2
        w_lin = np.sqrt((A["LZ"] ** 2 / A["ZZ"]).sum() / A["LL"].sum())
        w_real = np.sqrt((A["XZ"] ** 2 / A["ZZ"]).sum() / A["XX"].sum())
        g = A["XZ"] / A["ZZ"] / eta
        a = (v["s_p"] / eta) / np.sqrt(nu * (tp / (tp + th) ** 2).sum())
        y = a / (tp + th); u = tp / th
        pers.append((np.median(g / y), w_lin, w_real))
        for b in BANDS:
            m = (u >= b[0]) & (u < b[1])
            if m.sum() < 3: continue
            r = np.median(g[m] / y[m])
            out[b]["none"].append(r); out[b]["lin"].append(r / w_lin); out[b]["real"].append(r / w_real)
            out[b]["zrep"].append(w_lin * np.median(y[m] * tp[m] / (cT * rho)) * 4500)
q = lambda x: f"{np.median(x):.3g} [{np.quantile(x,.1):.3g},{np.quantile(x,.9):.3g}]"
print("per side: median g/y", q([p[0] for p in pers]), "| ω_lin", q([p[1] for p in pers]), "| ω_real", q([p[2] for p in pers]))
print("per-side (g/y)/ω_lin", q([p[0] / p[1] for p in pers]), "| frac within 2x",
      np.mean([0.5 < p[0] / p[1] < 2 for p in pers]))
print(f"{'band τ/θ₀':16s} z_meas/z_model(ω=1)        z_meas/z_rep(ω_lin)        z_meas/z_rep(ω_real)       z_rep(ω_lin) [q10,q90]")
for b in BANDS:
    o = out[b]
    print(f"{str(b):16s} {q(o['none']):26s} {q(o['lin']):26s} {q(o['real']):26s} {q(o['zrep'])}")
