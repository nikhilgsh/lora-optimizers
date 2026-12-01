"""L4 factor split at peak lr: z = g_j·κ_j·T/2 (measured per-row gain g, gate-calibrated own κ = τ/(c_T ρ)) against the
θ model z = y_j·κ_j·T/2 with y_j = a/(τ_j+θ₀), a = (s_p/η)/√(ν Σ_j τ_j/(τ_j+θ₀)²) (norm (N), noise-dominated).
Ratios per τ/θ₀ band: g/y (gain), g_lin/y (linearized linR gain incl. merged-Fro Γ_E), energy shares."""
import json, numpy as np
D = "/mnt/home/nghosh/lora/results/link_L4"
BANDS = [(0.05, 0.3), (0.3, 0.8), (0.8, 1.25), (1.25, 3), (3, 9), (9, 30), (30, 1e9)]
res = {b: {"g/y": [], "glin/y": [], "zmeas": [], "zmod": [], "zmod_rho1": []} for b in BANDS}
top = []
for part in ("attn", "mlp"):
    meta = json.load(open(f"{D}/{part}.json")); arr = np.load(f"{D}/{part}.npz")
    cT, eta, nu = meta["c_T"], meta["eta"], meta["nu"]
    for k, v in meta["per_side"].items():
        tau = arr[f"{k}_tau"]; th = v["theta0"]; rho = v["rho_inband"] if np.isfinite(v["rho_inband"]) else 1.2
        g = arr[f"{k}_XZ"] / arr[f"{k}_ZZ"] / eta
        glin = v["Gamma_E"] * arr[f"{k}_LZ"] / arr[f"{k}_ZZ"] / eta
        tp = np.clip(tau, 0, None)
        a = (v["s_p"] / eta) / np.sqrt(nu * (tp / (tp + th) ** 2).sum())
        y = a / (tp + th)
        kap = tp / (cT * rho)
        u = tp / th
        for b in BANDS:
            m = (u >= b[0]) & (u < b[1])
            if m.sum() < 3: continue
            r = res[b]
            r["g/y"].append(np.median(g[m] / y[m])); r["glin/y"].append(np.median(glin[m] / y[m]))
            r["zmeas"].append(np.median(g[m] * kap[m]) * 4500); r["zmod"].append(np.median(y[m] * kap[m]) * 4500)
            r["zmod_rho1"].append(np.median(y[m] * kap[m] * rho) * 4500)
        j = np.argmax(tp); top.append((u[j], g[j] / y[j], g[j] * kap[j] * 4500, y[j] * kap[j] * 4500))
q = lambda x: f"{np.median(x):.3g} [{np.quantile(x,.25):.3g},{np.quantile(x,.75):.3g}]"
print(f"{'τ/θ₀ band':14s} {'n':>3s}  {'g/y':22s} {'g_lin/y':22s} {'z_meas(own κ)':22s} {'z_model(own κ)':22s} {'z_model(Fisher κ)':22s}")
for b in BANDS:
    r = res[b]
    if r["g/y"]:
        print(f"{str(b):14s} {len(r['g/y']):3d}  {q(r['g/y']):22s} {q(r['glin/y']):22s} {q(r['zmeas']):22s} {q(r['zmod']):22s} {q(r['zmod_rho1']):22s}")
t = np.array(top)
print(f"top T-direction per side: τ/θ₀ {q(t[:,0])}; g/y {q(t[:,1])}; z_meas {q(t[:,2])}; z_model {q(t[:,3])}")
