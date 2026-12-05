"""SNR slope a (SNR ∝ tau^a) over all 224 sides at polon s4500 (fx_s4500_polon.pt in-sample s2, which matches the
cross-fit to median ratio 1.06, s2_xf_compare.log), three ways, pooled in log-tau bins per side:
 raw: SNR_j = s2_j / (tau_j - s2_j);  net: s2 net of the model noise floor (coupled_opt.own_reservoir construction);
 net/m: net SNR divided by the model's cross-side curvature factor m_j (log-corr 0.90 with measured head m).
The one-step optimum is p_j ∝ (SNR_j / m_j) / (tau_j + theta); a = 0 recovers the damped inverse.
# SPLIT: n/a (cached statistics; selects nothing)
"""
import importlib.util, numpy as np, torch
spec = importlib.util.spec_from_file_location("co", "/mnt/home/nghosh/lora/results/fspace/coupled_opt.py")
co = importlib.util.module_from_spec(spec); spec.loader.exec_module(co)
y = torch.tensor(np.concatenate([s["y"]["polon"] for s in co.sides]), device=co.DEV)
Rn = co.own_reservoir(y)                                     # 1/2 s2net / kappa
kap = co.TAU * co.NT / co.r; s2net = (2 * Rn * kap).cpu().numpy()
s2 = np.concatenate([s["s2"] for s in co.sides]); tau = co.TAU.cpu().numpy(); sid = co.SID.cpu().numpy()
z, _ = co.zeta_of(y, 1.0); Zl = torch.zeros(co.L_MODES, dtype=co.f64, device=co.DEV).index_add_(0, co.MODE, z)
m = (1 + co.C ** 4 * (Zl[co.MODE] - z) / z.clamp_min(1e-300)).cpu().numpy()
e = (tau * y.cpu().numpy() ** 2)
edges = np.array([-np.inf, -2, -1.5, -1, -0.5, 0, 0.5, 1, np.inf])
out = {k: [] for k in ("raw", "net", "net/m")}; frac_net = []
for i in range(co.NS):
    o = (sid == i) & (tau > 0); t = tau[o]; lt = np.log10(t / t.mean()); b = np.digitize(lt, edges) - 1
    n = np.clip(t - s2[o], 1e-300, None); ee = e[o] / e[o].sum()
    frac_net.append(s2net[o].sum() / max(s2[o].sum(), 1e-300))
    for k, num in (("raw", s2[o]), ("net", s2net[o]), ("net/m", s2net[o] / m[o])):
        c_, v_, w_ = [], [], []
        for q in range(len(edges) - 1):
            sel = b == q
            if sel.sum() >= 8 and num[sel].sum() > 0:
                c_.append(np.log10(np.median(t[sel]))); v_.append(np.log10(num[sel].sum() / n[sel].sum())); w_.append(ee[sel].sum())
        if len(c_) >= 3: out[k].append(np.polyfit(c_, v_, 1, w=np.sqrt(np.array(w_) + 1e-6))[0])
print(f"{co.NS} sides; net/raw s2 share: median {np.median(frac_net):.2f}")
print("Columns: SNR definition | slope a of SNR ∝ tau^a (step-energy-weighted bins), median over sides | q10 | q90")
for k, v in out.items():
    v = np.array(v); print(f"  {k:6s} | {np.median(v):+.2f} | {np.quantile(v,.1):+.2f} | {np.quantile(v,.9):+.2f}  (n={len(v)})")
print("SNR_NET_DONE")
