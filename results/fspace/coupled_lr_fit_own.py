"""Variant: persistent signal in each direction's OWN channel e_u (relaxes at the own rate), amplitude beta.
Own-channel signal loss per unit: 1/2 (s2net_u / kappa_u) [1 + s^2 zeta_u (h(G))_uu], h(g) = (e^{-g}-1)/g,
kappa_u = tau_u N / r. Noise as coupled_opt. beta from the real lr ladder (coupled_lr_fit.py), shape residuals reported.
# SPLIT: n/a (cached statistics; selects nothing)
"""
import importlib.util, math
import numpy as np, torch
spec = importlib.util.spec_from_file_location("co", "/mnt/home/nghosh/lora/results/fspace/coupled_opt.py")
co = importlib.util.module_from_spec(spec); spec.loader.exec_module(co)
torch.set_num_threads(16)
y = torch.tensor(np.concatenate([s["y"]["polon"] for s in co.sides]))
# s2 net of floor, per unit (same construction as coupled_opt.floor_rho2, kept per unit)
zeta1, _ = co.zeta_of(y, 1.0); Zp, w, pad, G, lam, V = co.blocks(zeta1)
g = {"np": np, "eta": co.eta, "B": co.B, "T": co.T, "TS": (4500,)}
src = open("/mnt/home/nghosh/lora/results/floor_split/floor_check.py").read(); exec(src[src.index("def e_grid"):src.index("zs = np.array")], g)
e45 = torch.tensor(np.interp(np.log(np.clip(lam.numpy(), co.ZG[0], co.ZG[-1])), np.log(co.ZG), g["e_grid"](co.ZG)[4500])) * (lam > 1e-7)
X = w[:, :, None] * V; AV = (co.sq * X + co.s2c * X.sum(1, keepdim=True)) / lam.clamp_min(1e-30).sqrt()[:, None, :]
snr_f = 2 * (AV ** 2 * e45[:, None, :]).sum(2)[co.MODE, co.SLOT]
s2 = torch.tensor(np.concatenate([s["s2"] for s in co.sides]))
s2net = (s2 / co.TAU.clamp_min(1e-30) - snr_f).clamp_min(0) * co.TAU
R_u = 0.5 * s2net / (co.TAU.clamp_min(1e-30) * co.NT / co.r)          # own-side reservoir per unit, nats
print(f"own-channel reservoir sum {R_u.sum().item():.3f} nats", flush=True)
ladder = {0.01: 0.35892, 0.03: 0.35562, 0.055: 0.34612, 0.08: 0.34426, 0.12: 0.34405, 0.19: 0.3468, 0.3: 0.35549}
A = np.array(sorted(ladder)) / 0.12; Lr = np.array([ladder[k] for k in sorted(ladder)])
N, S = [], []
for a in A:
    zeta, _ = co.zeta_of(y, float(a)); Zp, w, pad, G, lam, V = co.blocks(zeta)
    e, _ = co.e_and_de(lam); noise = (co.r / co.NT) * (e * (lam > 1e-7)).sum().item()
    h, _ = co.h_and_dd(lam)
    huu = ((V ** 2) * h[:, None, :]).sum(2)[co.MODE, co.SLOT]
    sig = (R_u * (1 + co.sq * zeta * huu)).sum().item()
    N.append(noise); S.append(sig); print(f"alpha {a:.3f}: noise {noise:.5f} own-signal(beta=1) {sig:.5f}", flush=True)
N, S = np.array(N), np.array(S); i1 = int(np.argmin(abs(A - 1)))
dN, dS, dR = N - N[i1], S - S[i1], Lr - Lr[i1]
beta = float((dS @ (dR - dN)) / (dS @ dS)); pred = dN + beta * dS
print(f"beta = {beta:.3f}  (own reservoir x beta = {beta * R_u.sum().item():.3f} nats)")
for a, p, rr in zip(A, pred, dR): print(f"  alpha {a:.3f}: model dL {p:+.4f}  real dL {rr:+.4f}")
# two-constant diagnostic: noise scale gamma and beta jointly (least squares), to locate which term is off
Xm = np.stack([dN, dS], 1); gam, bet = np.linalg.lstsq(Xm, dR, rcond=None)[0]
print(f"diagnostic joint fit: noise x {gam:.3f}, signal beta {bet:.3f}; residual rms {np.sqrt(np.mean((Xm @ [gam, bet] - dR) ** 2)):.4f}")
print("OWN_FIT_DONE")
