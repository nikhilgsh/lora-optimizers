"""Second-half loss drop of the polon run predicted by the calibrated shared-mode model (real_coupled_calib.py),
against the realized 0.3812 -> 0.3446 (results/polon_seed1/ref.out, steps 4500 -> 9000).
Per shared mode l: G_l = (1-c^2) diag(zeta) + c^2 sqrt(zeta) sqrt(zeta)^T, eigenvalues = coupled run relaxations z_i.
Noise at step t: (r/N) sum_i e_{z_i}(t), e from side_traj's e_grid (floor_check recursion).
Signal: coherent in the shared mode, rho_l^2 = sum_{u in l} s2_u / (N c^2 sum tau_u);
  loss r sum_l 1/2 rho_l^2 q_l(f), q_l = 1 + c^2 sqrt(zeta)^T [(e^{-f G} - 1)/G] sqrt(zeta), f = remaining share of S
  (1/4 from step 4500 of a linear decay).
Variants: c from the mu2 fit, and the own-only limit c = 0 (signal priced at own-side curvature) for contrast.
# SPLIT: n/a (cached statistics; selects nothing)
"""
import math, numpy as np, torch
L_MODES, T, NT, r = 2048, 9000, 23456, 256
src = open("results/floor_split/floor_check.py").read()
T_ = T; eta = 1 - np.arange(T) / T; B = 0.9; TS = (2000, 4500, 7000, 9000)
exec(src[src.index("def e_grid"):src.index("zs = np.array")])
ZG = np.logspace(-6, 5, 1101); EG = e_grid(ZG)
d = torch.load("results/matched_states/fx_s4500_polon.pt", map_location="cpu", weights_only=False)
raw, meta = d["side_stats"]["raw"], d["meta"]; nu, et = float(meta["nu"]), float(meta["eta"])
def units(metric):
    Z, S2, TAU, L = [], [], [], []
    for key, s in raw.items():
        tau = np.clip(s["tau"].double().numpy(), 0, None); sp = s["s_p"]
        if not tau.sum() > 0 or not sp > 0: continue
        K = 2 * (sp * T / (2 * et)) / ((s["r"] / NT) * math.sqrt(nu))
        y = np.asarray(s["y"][metric], dtype=np.float64)[: len(tau)]
        Z.append(K * tau * y / math.sqrt(float((tau * y * y).sum())))
        S2.append(np.clip(s["s2"].double().numpy()[: len(tau)], 0, None)); TAU.append(tau)
        L.append(np.minimum((np.arange(len(tau)) * L_MODES) // s["d"], L_MODES - 1))
    return [np.concatenate(a) for a in (Z, S2, TAU, L)]
def evaluate(metric, c):
    z, s2, tau, l = units(metric)
    order = np.argsort(l, kind="stable"); z, s2, tau, l = z[order], s2[order], tau[order], l[order]
    cnt = np.bincount(l, minlength=L_MODES); P = cnt.max(); off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    slot = np.arange(len(l)) - off[l]
    Zp = np.zeros((L_MODES, P)); Zp[l, slot] = z
    w = torch.tensor(np.sqrt(Zp)); s2c = c * c
    G = (1 - s2c) * torch.diag_embed(torch.tensor(Zp)) + s2c * w[:, :, None] * w[:, None, :]
    ev, V = torch.linalg.eigh(G); ev = ev.clamp_min(0)
    zz = np.clip(ev.numpy().ravel(), ZG[0], ZG[-1])
    noise = {t: (r / NT) * float(np.interp(np.log(zz), np.log(ZG), EG[t])[ev.numpy().ravel() > 1e-9].sum()) for t in (4500, 9000)}
    rho2 = np.bincount(l, s2, L_MODES) / (NT * max(s2c, 1e-12) * np.maximum(np.bincount(l, tau, L_MODES), 1e-30))
    proj = (V.transpose(1, 2) @ w[:, :, None]).squeeze(-1)            # V^T sqrt(zeta)
    def q(f):
        g = ev * f; h = torch.where(g > 1e-12, (torch.exp(-g) - 1) / ev.clamp_min(1e-30), -f * torch.ones_like(g))
        return (1 + s2c * (proj ** 2 * h).sum(1)).numpy()
    sig = {4500: r * 0.5 * (rho2 * q(0.0)).sum(), 9000: r * 0.5 * (rho2 * q(0.25)).sum()}
    return noise, sig
for metric in []:
    for c in [0.610]:
        noise, sig = evaluate(metric, c)
        dn, ds = noise[4500] - noise[9000], sig[4500] - sig[9000]
        print(f"{metric:8s} c {c:.3f}: noise 4500 {noise[4500]:.4f} -> 9000 {noise[9000]:.4f} (drop {dn:.4f}); "
              f"signal {sig[4500]:.4f} -> {sig[9000]:.4f} (drop {ds:.4f}); total drop {dn+ds:.4f} vs realized 0.0366")
print("DROP_DONE")

# ---- floor part of the measured signal: SNR_floor_u = 2 sum_i (a_u . v_i)^2 e_{z_i}(4500), per unit, vs measured s2/tau
def floor_snr(metric, c, t=4500):
    z, s2, tau, l = units(metric)
    order = np.argsort(l, kind="stable"); z, s2, tau, l = z[order], s2[order], tau[order], l[order]
    cnt = np.bincount(l, minlength=L_MODES); P = cnt.max(); off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    slot = np.arange(len(l)) - off[l]
    Zp = np.zeros((L_MODES, P)); Zp[l, slot] = z
    w = torch.tensor(np.sqrt(Zp)); s2c = c * c
    G = (1 - s2c) * torch.diag_embed(torch.tensor(Zp)) + s2c * w[:, :, None] * w[:, None, :]
    ev, W = torch.linalg.eigh(G); ev = ev.clamp_min(0)
    e = torch.tensor(np.interp(np.log(np.clip(ev.numpy(), ZG[0], ZG[-1])), np.log(ZG), EG[t])) * (ev > 1e-9)
    # a_u . v_i = ((s^2 I + c^2 11^T)(sqrt(zeta) o w_i))_u / sqrt(g_i)
    X = w[:, :, None] * W                                                # (L, P, P): sqrt(zeta_u) w_iu
    AV = ((1 - s2c) * X + s2c * X.sum(1, keepdim=True)) / ev.clamp_min(1e-30).sqrt()[:, None, :]
    snr_f = 2 * (AV ** 2 * e[:, None, :]).sum(2).numpy()[l, slot]
    return z, s2 / np.maximum(tau, 1e-30), snr_f, tau
z, snr_m, snr_f, tau = floor_snr("polon", 0.610)
q = np.quantile(z, [0, .5, .9, .99, .999, 1])
print("polon s4500: measured SNR vs model floor SNR, pooled by own-side z band (sum s2 / sum tau)")
for a, b in zip(q[:-1], q[1:]):
    m = (z >= a) & (z <= b)
    print(f"  z in [{a:9.3g}, {b:9.3g}]  n {m.sum():7d}  measured {np.sum(snr_m[m]*tau[m])/np.sum(tau[m]):.2e}  floor {np.sum(snr_f[m]*tau[m])/np.sum(tau[m]):.2e}  floor/measured {np.sum(snr_f[m]*tau[m])/np.sum(snr_m[m]*tau[m]):.2f}")
print("FLOOR_DONE")

# ---- drop with the persistent signal net of the floor: s2_sig = max(s2 - snr_floor * tau, 0)
_units = units
def units(metric):                                     # noqa: F811  (signal net of the model floor)
    z, s2, tau, l = _units(metric)
    zf, _, snr_f, tf = floor_snr.__wrapped__(metric, 0.610) if hasattr(floor_snr, "__wrapped__") else (None, None, None, None)
    return z, s2, tau, l
z0, snr_m0, snr_f0, tau0 = floor_snr("polon", 0.610)
z_u, s2_u, tau_u, l_u = _units("polon")
order = np.argsort(l_u, kind="stable")
s2_net_sorted = np.clip(snr_m0 - snr_f0, 0, None) * tau0          # floor_snr returns mode-sorted order
s2_net = np.empty_like(s2_net_sorted); s2_net[order] = s2_net_sorted
def units(metric):                                     # noqa: F811
    z, s2, tau, l = _units(metric)
    return z, s2_net, tau, l
noise, sig = evaluate("polon", 0.610)
dn, ds = noise[4500] - noise[9000], sig[4500] - sig[9000]
print(f"polon, signal net of floor: noise drop {dn:.4f}, signal {sig[4500]:.4f} -> {sig[9000]:.4f} (drop {ds:.4f}); total {dn+ds:.4f} vs realized 0.0366")
print("NET_DROP_DONE")
