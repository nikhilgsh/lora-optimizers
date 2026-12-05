"""Final-loss optimal per-side d-side gains inside the calibrated shared-mode model (real_coupled_calib.py, c = 0.610),
compared with polon/cand gains and the raw damped inverse y = 1/(tau + theta * mean tau), each at its tuned global lr.

Model (statistics of matched_states/fx_s4500_polon.pt held over the run; inverse-like region only, see calib log):
  zeta_u = alpha K_s tau_u y_u / sqrt(sum_{side} tau y^2)                       (own-side run relaxation, merged norm)
  per shared mode l: G_l = s^2 diag(zeta) + c^2 w w^T, w = sqrt(zeta), s^2 = 1 - c^2
  L = (r/N) sum_l sum_i e(lambda_i(G_l))  +  r sum_l 1/2 rho_l^2 [1 + c^2 w^T h(G_l) w],  h(g) = (e^{-g} - 1)/g
  e(z) = e_z(T) of floor_check (end-of-run residual); rho_l^2 from s2 net of the model floor (real_coupled_drop.py).
Gradient: analytic (Daleckii-Krein with divided differences), checked against finite differences at start.
The oracle box: |log(y/y_polon)| <= log 8 per direction (stays in the inverse-like region where the linear step holds).
# SPLIT: n/a (cached statistics; selects nothing)
"""
import math, sys, time
import os
import numpy as np, torch
DEV = torch.device(os.environ.get('CO_DEVICE', 'cpu'))
torch.set_num_threads(16)
f64 = torch.float64
L_MODES, T, NT, r, C = 2048, 9000, 23456, 256, 0.610
eta = 1 - np.arange(T) / T; B = 0.9; TS = (9000,)
src = open("/mnt/home/nghosh/lora/results/floor_split/floor_check.py").read()
exec(src[src.index("def e_grid"):src.index("zs = np.array")])
ZG = np.logspace(-6, 5, 1101); EG = e_grid(ZG)[9000]
LZ, LE = torch.tensor(np.log(ZG), device=DEV), torch.tensor(np.log(np.maximum(EG, 1e-300)), device=DEV)
SL = (LE[1:] - LE[:-1]) / (LZ[1:] - LZ[:-1])


def e_and_de(z):
    """e(z) and de/dz by log-log linear interpolation of the e_z(T) grid."""
    lz = torch.log(z.clamp(ZG[0], ZG[-1]))
    k = torch.searchsorted(LZ, lz).clamp(1, len(LZ) - 1) - 1
    le = LE[k] + SL[k] * (lz - LZ[k]); e = torch.exp(le)
    return e, e * SL[k] / z.clamp(ZG[0], ZG[-1])


d = torch.load("/mnt/home/nghosh/lora/results/matched_states/fx_s4500_polon.pt", map_location="cpu", weights_only=False)
raw, meta = d["side_stats"]["raw"], d["meta"]; nu, et = float(meta["nu"]), float(meta["eta"])
sides = []
for key, s in raw.items():
    tau = np.clip(s["tau"].double().numpy(), 0, None)
    if not tau.sum() > 0 or not s["s_p"] > 0: continue
    K = 2 * (s["s_p"] * T / (2 * et)) / ((s["r"] / NT) * math.sqrt(nu))
    sides.append(dict(key=key, tau=tau, K=K, d=s["d"], y={m: np.asarray(s["y"][m], dtype=np.float64)[: len(tau)] for m in ("polon", "cand")},
                      s2=np.clip(s["s2"].double().numpy()[: len(tau)], 0, None)))
tau_all = np.concatenate([s["tau"] for s in sides]); side_id = np.concatenate([np.full(len(s["tau"]), i) for i, s in enumerate(sides)])
Kside = np.array([s["K"] for s in sides])
mode = np.concatenate([np.minimum((np.arange(len(s["tau"])) * L_MODES) // s["d"], L_MODES - 1) for s in sides])
order = np.argsort(mode, kind="stable"); cnt = np.bincount(mode, minlength=L_MODES); P = cnt.max()
off = np.concatenate([[0], np.cumsum(cnt)[:-1]]); slot = np.empty(len(mode), dtype=np.int64)
slot[order] = np.arange(len(mode)) - off[mode[order]]
MODE, SLOT = torch.tensor(mode, device=DEV), torch.tensor(slot, device=DEV)
TAU, SID, KS = torch.tensor(tau_all, device=DEV), torch.tensor(side_id, device=DEV), torch.tensor(Kside, device=DEV)
NS = len(sides)
s2c = C * C; sq = 1 - s2c

# persistent signal net of the model floor at polon (real_coupled_drop.py): recompute here for self-containment
def blocks(zeta):
    Zp = torch.zeros(L_MODES, P, dtype=f64, device=DEV); Zp[MODE, SLOT] = zeta
    w = Zp.clamp_min(0).sqrt()
    pad = torch.zeros(L_MODES, P, dtype=f64, device=DEV); pad[MODE, SLOT] = 1.0
    jit = (1 - pad) * (1e-9 * (1 + torch.arange(P, dtype=f64, device=DEV)))     # distinct tiny diagonal on padded slots
    G = sq * torch.diag_embed(Zp + jit) + s2c * w[:, :, None] * w[:, None, :]
    lam, V = torch.linalg.eigh(G)
    return Zp, w, pad, G, lam.clamp_min(0), V


def zeta_of(y, alpha):
    ss = torch.zeros(NS, dtype=f64, device=DEV).index_add_(0, SID, TAU * y * y)
    return alpha * KS[SID] * TAU * y / ss[SID].sqrt(), ss


def floor_rho2(y_polon):
    zeta, _ = zeta_of(y_polon, 1.0)
    Zp, w, pad, G, lam, V = blocks(zeta)
    src_e = open("/mnt/home/nghosh/lora/results/floor_split/floor_check.py").read()
    g = {"np": np, "eta": eta, "B": B, "T": T, "TS": (4500,)}; exec(src_e[src_e.index("def e_grid"):src_e.index("zs = np.array")], g)
    e45 = torch.tensor(np.interp(np.log(np.clip(lam.cpu().numpy(), ZG[0], ZG[-1])), np.log(ZG), g["e_grid"](ZG)[4500]), device=DEV) * (lam > 1e-7)
    X = w[:, :, None] * V
    AV = (sq * X + s2c * X.sum(1, keepdim=True)) / lam.clamp_min(1e-30).sqrt()[:, None, :]
    snr_f = 2 * (AV ** 2 * e45[:, None, :]).sum(2)[MODE, SLOT]
    s2 = torch.tensor(np.concatenate([s["s2"] for s in sides]), device=DEV)
    s2net = (s2 / TAU.clamp_min(1e-30) - snr_f).clamp_min(0) * TAU
    num = torch.zeros(L_MODES, dtype=f64, device=DEV).index_add_(0, MODE, s2net); den = torch.zeros(L_MODES, dtype=f64, device=DEV).index_add_(0, MODE, TAU)
    return num / (NT * s2c * den.clamp_min(1e-30))


def h_and_dd(lam):
    """h(g) = (e^-g - 1)/g at eigenvalues and its divided-difference matrix (Daleckii-Krein), per block."""
    g = lam
    h = torch.where(g > 1e-10, torch.expm1(-g) / g.clamp_min(1e-30), -1 + g / 2)
    hp = torch.where(g > 1e-6, (-g * torch.exp(-g) - torch.expm1(-g)) / g.clamp_min(1e-30) ** 2, 0.5 - g / 3)
    di = g[:, :, None] - g[:, None, :]
    dd = torch.where(di.abs() > 1e-9 * (1 + g[:, :, None].abs()), (h[:, :, None] - h[:, None, :]) / torch.where(di.abs() > 0, di, torch.ones_like(di)),
                     0.5 * (hp[:, :, None] + hp[:, None, :]))
    return h, dd


def loss_grad(y, alpha, rho2, want_grad=True):
    zeta, ss = zeta_of(y, alpha)
    Zp, w, pad, G, lam, V = blocks(zeta)
    e, de = e_and_de(lam)
    live = (lam > 1e-7).to(f64)
    noise = (r / NT) * (e * live).sum()
    h, dd = h_and_dd(lam)
    Vw = (V.transpose(1, 2) @ w[:, :, None]).squeeze(-1)                 # V^T w
    quad = (Vw ** 2 * h).sum(1)                                          # w^T h(G) w
    sig = r * 0.5 * (rho2 * (1 + s2c * quad)).sum()
    L = noise + sig
    if not want_grad:
        return L.item(), noise.item(), sig.item(), None
    # dL/dG: noise part V diag(de) V^T (r/N); signal part r/2 rho^2 c^2 V (dd o (V^T w w^T V)) V^T
    Mn = (r / NT) * (V * (de * live)[:, None, :]) @ V.transpose(1, 2)
    inner = dd * (Vw[:, :, None] * Vw[:, None, :])
    Ms = (r * 0.5 * rho2 * s2c)[:, None, None] * (V @ inner @ V.transpose(1, 2))
    Gbar = Mn + Ms
    hw = (V @ (h * Vw)[:, :, None]).squeeze(-1)                          # h(G) w
    # zeta_u enters through diag (sq) and w_u = sqrt(zeta_u) (c^2 w w^T and the explicit w in the signal quadratic)
    dzeta_p = sq * torch.diagonal(Gbar, dim1=1, dim2=2) \
        + (s2c * 2 * (Gbar @ w[:, :, None]).squeeze(-1) + (r * 0.5 * rho2 * s2c)[:, None] * 2 * hw) / (2 * w.clamp_min(1e-30))
    dz = dzeta_p[MODE, SLOT]
    # chain to y: zeta = alpha K tau y / sqrt(ss), ss = sum_side tau y^2
    a = alpha * KS[SID] * TAU
    gsum = torch.zeros(NS, dtype=f64, device=DEV).index_add_(0, SID, dz * a * y)
    gy = dz * a / ss[SID].sqrt() - gsum[SID] * TAU * y / ss[SID] ** 1.5
    galpha = (dz * zeta).sum() / alpha
    return L.item(), noise.item(), sig.item(), (gy, galpha)


if __name__ == "__main__":
    y_pol = torch.tensor(np.concatenate([s["y"]["polon"] for s in sides]))
    t0 = time.time(); rho2 = floor_rho2(y_pol); print(f"rho2 ready [{time.time()-t0:.0f}s]; reservoir {r*0.5*rho2.sum().item():.4f} nats", flush=True)
    t0 = time.time(); L, n_, s_, (gy, ga) = loss_grad(y_pol, 1.0, rho2); print(f"polon L {L:.5f} (noise {n_:.5f}, signal {s_:.5f}) [{time.time()-t0:.1f}s/eval]", flush=True)
    # finite-difference check on a few coordinates and alpha
    rng = np.random.default_rng(0); idx = rng.choice(len(y_pol), 6, replace=False)
    for i in idx:
        hh = 1e-4 * y_pol[i].item(); yp = y_pol.clone(); yp[i] += hh; ym = y_pol.clone(); ym[i] -= hh
        fd = (loss_grad(yp, 1.0, rho2, False)[0] - loss_grad(ym, 1.0, rho2, False)[0]) / (2 * hh)
        print(f"  FD check y[{i}]: fd {fd:.4e} analytic {gy[i].item():.4e}", flush=True)
    fd = (loss_grad(y_pol, 1.0 + 1e-4, rho2, False)[0] - loss_grad(y_pol, 1.0 - 1e-4, rho2, False)[0]) / 2e-4
    print(f"  FD check alpha: fd {fd:.4e} analytic {ga.item():.4e}")
    print("COUPLED_OPT_CHECK_DONE")


# ---------------- own-channel persistent signal (selected by the lr-ladder fit, coupled_lr_fit_own.log) ----------------
BETA_OWN = 0.052


def own_reservoir(y_polon):
    """R_u = 1/2 s2net_u / kappa_u (nats), s2 net of the model floor at polon s4500; kappa_u = tau_u N / r."""
    zeta1, _ = zeta_of(y_polon, 1.0); Zp, w, pad, G, lam, V = blocks(zeta1)
    g = {"np": np, "eta": eta, "B": B, "T": T, "TS": (4500,)}
    src_e = open("/mnt/home/nghosh/lora/results/floor_split/floor_check.py").read()
    exec(src_e[src_e.index("def e_grid"):src_e.index("zs = np.array")], g)
    e45 = torch.tensor(np.interp(np.log(np.clip(lam.cpu().numpy(), ZG[0], ZG[-1])), np.log(ZG), g["e_grid"](ZG)[4500]), device=DEV) * (lam > 1e-7)
    X = w[:, :, None] * V
    AV = (sq * X + s2c * X.sum(1, keepdim=True)) / lam.clamp_min(1e-30).sqrt()[:, None, :]
    snr_f = 2 * (AV ** 2 * e45[:, None, :]).sum(2)[MODE, SLOT]
    s2 = torch.tensor(np.concatenate([s["s2"] for s in sides]), device=DEV)
    s2net = (s2 / TAU.clamp_min(1e-30) - snr_f).clamp_min(0) * TAU
    return 0.5 * s2net / (TAU.clamp_min(1e-30) * NT / r)


def loss_grad_own(y, alpha, R_u, beta=BETA_OWN, want_grad=True):
    """Final loss with own-channel signal: noise (r/N) sum e(lambda) + sum_u beta R_u [1 + s^2 zeta_u h(G)_uu]."""
    zeta, ss = zeta_of(y, alpha)
    Zp, w, pad, G, lam, V = blocks(zeta)
    e, de = e_and_de(lam)
    live = (lam > 1e-7).to(f64)
    noise = (r / NT) * (e * live).sum()
    h, dd = h_and_dd(lam)
    Hdiag = ((V ** 2) * h[:, None, :]).sum(2)                             # h(G)_uu per block slot
    bP = torch.zeros(L_MODES, P, dtype=f64, device=DEV); bP[MODE, SLOT] = beta * R_u
    sig = (bP * (1 + sq * Zp * Hdiag)).sum()
    L = noise + sig
    if not want_grad:
        return L.item(), noise.item(), sig.item(), None
    Mn = (r / NT) * (V * (de * live)[:, None, :]) @ V.transpose(1, 2)
    cvec = bP * sq * Zp                                                   # weights on dh(G)_uu/dG
    inner = dd * (V.transpose(1, 2) @ (cvec[:, :, None] * V))
    Ms = V @ inner @ V.transpose(1, 2)
    Gbar = Mn + Ms
    dzeta_p = sq * torch.diagonal(Gbar, dim1=1, dim2=2) + s2c * (Gbar @ w[:, :, None]).squeeze(-1) / w.clamp_min(1e-30) \
        + bP * sq * Hdiag
    dz = dzeta_p[MODE, SLOT]
    a = alpha * KS[SID] * TAU
    gsum = torch.zeros(NS, dtype=f64, device=DEV).index_add_(0, SID, dz * a * y)
    gy = dz * a / ss[SID].sqrt() - gsum[SID] * TAU * y / ss[SID] ** 1.5
    galpha = (dz * zeta).sum() / alpha
    return L.item(), noise.item(), sig.item(), (gy, galpha)


# ---------------- fast eigensolver for G = diag(d) + rho w w^T (secular equation), CO_SECULAR=1 ----------------
def _secular_eigh(dvec, w, rho, iters=62):
    """Eigenpairs of diag(dvec) + rho w w^T per block (rho > 0). Entries with w == 0 are deflated (lambda = d, v = e_i).
    Roots by bisection in delta = lambda - d_k on (d_k, d_{k+1}); eigenvectors v_i ∝ w_i / (d_i - lambda)."""
    Bn, Pn = dvec.shape
    act = w > 0
    key = torch.where(act, dvec, torch.full_like(dvec, -1e300))
    key, idx = torch.sort(key, dim=1)
    ds = torch.gather(dvec, 1, idx); ws = torch.gather(w, 1, idx); acts = torch.gather(act, 1, idx)
    w2 = torch.where(acts, ws * ws, torch.zeros_like(ws))
    upper = ds[:, -1] + rho * w2.sum(1) * (1 + 1e-12) + 1e-300
    dnext = torch.cat([ds[:, 1:], upper[:, None]], 1)
    gap = dnext - ds                                                   # (B, P) interval widths
    diff = ds[:, None, :] - ds[:, :, None]                             # (B, k, i): d_i - d_k
    lo = torch.zeros_like(gap); hi = gap.clone()
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        den = diff - mid[:, :, None]
        fval = 1 + rho * (w2[:, None, :] / torch.where(den == 0, torch.full_like(den, 1e-300), den)).sum(2)
        neg = fval < 0
        lo = torch.where(neg, mid, lo); hi = torch.where(neg, hi, mid)
    delta = 0.5 * (lo + hi)
    den = diff - delta[:, :, None]
    Vk = ws[:, None, :] / torch.where(den == 0, torch.full_like(den, 1e-300), den)          # (B, k, i)
    Vk = Vk * acts[:, None, :]
    Vk = Vk / Vk.norm(dim=2, keepdim=True).clamp_min(1e-300)
    lam_s = ds + delta
    eye = torch.eye(Pn, dtype=dvec.dtype, device=dvec.device).expand(Bn, Pn, Pn)
    Vk = torch.where(acts[:, :, None], Vk, eye)                         # deflated columns k: e_k
    lam_s = torch.where(acts, lam_s, ds)
    Vs = Vk.transpose(1, 2)                                             # (B, i, k), rows in sorted order
    V = torch.empty_like(Vs).scatter_(1, idx[:, :, None].expand(Bn, Pn, Pn), Vs)
    return lam_s, V


if os.environ.get("CO_SECULAR") == "1":
    def blocks(zeta):                                                   # noqa: F811 — same outputs as the eigh version
        Zp = torch.zeros(L_MODES, P, dtype=f64, device=DEV); Zp[MODE, SLOT] = zeta
        w = Zp.clamp_min(0).sqrt()
        pad = torch.zeros(L_MODES, P, dtype=f64, device=DEV); pad[MODE, SLOT] = 1.0
        jit = (1 - pad) * (1e-9 * (1 + torch.arange(P, dtype=f64, device=DEV)))
        G = sq * torch.diag_embed(Zp + jit) + s2c * w[:, :, None] * w[:, None, :]
        lam, V = _secular_eigh(sq * (Zp + jit), w, s2c)
        return Zp, w, pad, G, lam.clamp_min(0), V
