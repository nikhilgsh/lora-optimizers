"""Offline flatness of A = Y^1/2 T̂ Y^1/2 for d-side preconditioners on the saved snr_dir blocks.
usage: python flatness.py <blocks dir> <out json> [side substrings...]
Per side: T̂ = mean_t Z_tᵀZ_t (raw, t = steps 200..400), Ŝ = mean_t sym(Z_tᵀZ_{t+1}) (raw; analyze.py uses D-whitened
coords, the weights below are congruence-invariant so the same). Tracker state U, K, ℓ, oiD, m at step 400.
Family: D_p = m^(1-p) oiD^p (p=0 cand, p=1 Φ); ℓ' = ℓ e^s; K'_j = ℓ' (K_j/ℓ')^(e^t) (log-weights shrunk toward the level,
t=0 -> K, t->-inf -> ℓ'). Y = D^-1/2 [ (1/ℓ')(I-UUᵀ) + U K'^-1 Uᵀ ] D^-1/2.
F = Var(a)/E[a²] = 1 - (tr A)²/(d tr A²): closed form via T̃ = D^-1/2 T̂ D^-1/2, X = UᵀT̃U, y_j = ‖T̃u_j‖² (no eigh).
F_S: eigh of M = G T̂ Gᵀ, G = N'^-1/2 D^-1/2 (GᵀG = Y); w_i = max(v_iᵀ G Ŝ Gᵀ v_i, 0)/Σ; F_S = 1 - (Σw a)²/Σw a²."""
import glob, json, os, sys, time
import numpy as np
import torch
from scipy.optimize import minimize

DIR, OUTJ = sys.argv[1], sys.argv[2]
SEL = sys.argv[3:]
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
LFAC = [0.25, 0.5, 1.0, 2.0, 4.0]
PG = np.round(np.arange(-1, 2.0001, 0.05), 4)
SG = np.round(np.arange(-4, 4.0001, 0.1), 4)
TG = np.round(np.arange(-4, 2.0001, 0.1), 4)


def run(path):
    t0 = time.time()
    rec = torch.load(path, weights_only=False, map_location="cpu")
    Z = rec["Z"].to(dev)
    T, r, d = Z.shape
    steps = np.array(rec["steps"]); assert np.all(np.diff(steps) == 1)
    That = torch.zeros(d, d, device=dev); Sx = torch.zeros(d, d, device=dev)
    for i in range(T):
        That += Z[i].T @ Z[i]
        if i < T - 1:
            Sx += Z[i].T @ Z[i + 1]
    That /= T; Sx /= (T - 1)
    Shat = 0.5 * (Sx + Sx.T)
    del Z, Sx; torch.cuda.empty_cache()
    sc = That.diagonal().mean(); That /= sc; Shat /= sc
    U = torch.linalg.qr(rec["U"].to(dev).double())[0].float()
    k = U.shape[1]
    K, l = rec["K"].to(dev).double(), float(rec["l"])
    lK = (K / l).log()                     # log K relative to level
    Dphi, m = rec["D"].to(dev).double(), rec["m"].to(dev).double()
    assert (K > 0).all() and (Dphi > 0).all() and (m > 0).all()
    lm, lphi = m.log(), Dphi.log()
    t_load = time.time() - t0

    def Dp(p):
        x = (1 - p) * lm + p * lphi
        return (x - x.mean()).exp()           # scale-free

    def stats(p):
        Di = Dp(p).rsqrt().float()
        Tt = Di[:, None] * That * Di[None]
        TU = Tt @ U
        return dict(tr=Tt.diagonal().sum().double(), f2=Tt.square().sum().double(), X=(U.T @ TU).double(),
                    y=TU.square().sum(0).double())

    def Fclosed(st, s, t):
        """vectorized over s (S,), t (Tn,) -> (S, Tn); units: ℓ := 1 (common scale drops out)."""
        s = torch.as_tensor(s, device=dev, dtype=torch.float64)[:, None, None]
        t = torch.as_tensor(t, device=dev, dtype=torch.float64)[None, :, None]
        lp = s                                              # log ℓ'/ℓ
        lKp = lp + t.exp() * (lK[None, None] - lp)          # log K'/ℓ
        w = (-lp).exp()                                     # 1/ℓ'
        C = (-lKp).exp() - w                                # (S,Tn,k)
        X, y = st["X"], st["y"]
        trA = w[..., 0] * st["tr"] + (C * X.diagonal()).sum(-1)
        trA2 = w[..., 0] ** 2 * st["f2"] + 2 * w[..., 0] * (C * y).sum(-1) + torch.einsum("abi,ij,abj->ab", C, X.square(), C)
        return 1 - trA ** 2 / (d * trA2)

    def eig_eval(p, s, t):
        D = Dp(p)
        lKp = s + np.exp(t) * (lK - s)
        wh = np.exp(-s / 2)
        c = ((-lKp / 2).exp() - wh).float()
        Di = D.rsqrt().float()
        def G(Mx):  # G Mx Gᵀ with G = N^-1/2 D^-1/2
            Mx = Di[:, None] * Mx * Di[None]
            Mx = wh * Mx + U @ (c[:, None] * (U.T @ Mx))
            return wh * Mx + (Mx @ U * c) @ U.T
        M = G(That); M = 0.5 * (M + M.T)
        a, V = torch.linalg.eigh(M.double() if d <= 2048 else M)
        V = V.float()
        sM = G(Shat)
        si = ((V.T @ sM) * V.T).sum(1).double(); a = a.double()
        wt = si.clamp_min(0); wt = wt / wt.sum()
        F = 1 - a.mean() ** 2 / a.square().mean()
        FS = 1 - (wt * a).sum() ** 2 / (wt * a.square()).sum()
        w2 = (si / a).clamp_min(0); w2 = w2 / w2.sum()       # gain-invariant signal fraction s_i/a_i
        FS2 = 1 - (w2 * a).sum() ** 2 / (w2 * a.square()).sum()
        top = a.sort(descending=True).values
        return dict(F=F.item(), FS=FS.item(), FS2=FS2.item(), lmax_over_mean=(top[0] / a.mean()).item(),
                    frac_neg_s=(si < 0).double().mean().item(), a_min_over_mean=(top[-1] / a.mean()).item(),
                    w_eff_n=(1 / wt.square().sum()).item(), wmean_a_over_mean=((wt * a).sum() / a.mean()).item())

    out = dict(name=rec["name"], side=rec["side"], d=d, k=k, l=l, K_over_l_median=float((K / l).median()),
               K_over_l_min=float((K / l).min()), Dlogcorr=float(np.corrcoef(lm.cpu(), lphi.cpu())[0, 1]))
    # (1) ladder, eigh-based (and closed-form check)
    te = time.time()
    lad = {}
    for nm, p in (("phi", 1.0), ("cand", 0.0)):
        st = stats(p)
        for f in LFAC:
            e = eig_eval(p, np.log(f), 0.0)
            e["F_closed"] = Fclosed(st, [np.log(f)], [0.0]).item()
            assert abs(e["F_closed"] - e["F"]) < 2e-3 * max(1e-3, e["F"]) + 1e-5, (nm, f, e)
            lad[f"{nm}_x{f}"] = e
    out["ladder"] = lad
    t_eig = (time.time() - te) / (2 * len(LFAC))
    # (2) F optimum: dense grid in closed form, then Nelder-Mead polish (p clipped to [-1, 2])
    Fg = np.zeros((len(PG), len(SG), len(TG)))
    for i, p in enumerate(PG):
        Fg[i] = Fclosed(stats(p), SG, TG).cpu().numpy()
    i, j, kk = np.unravel_index(np.argmin(Fg), Fg.shape)
    cache = {}
    def fobj(x):
        p = float(np.clip(x[0], -1, 2))
        if p not in cache: cache[p] = stats(p)
        return Fclosed(cache[p], [x[1]], [x[2]]).item() + 10 * max(0, abs(x[0] - 0.5) - 1.5)
    res = minimize(fobj, [PG[i], SG[j], TG[kk]], method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-7, maxfev=400))
    ps, ss, ts = float(np.clip(res.x[0], -1, 2)), float(res.x[1]), float(res.x[2])
    # profiles: best F over others at fixed p / fixed s (t free)
    out["F_opt"] = dict(p=ps, s=ss, t=ts, l_factor=float(np.exp(ss)), shrink=float(np.exp(ts)), F=float(res.fun),
                        grid_argmin=[float(PG[i]), float(SG[j]), float(TG[kk])],
                        at_edge=dict(p=bool(i in (0, len(PG) - 1)), s=bool(j in (0, len(SG) - 1)), t=bool(kk in (0, len(TG) - 1))),
                        eig_at_opt=eig_eval(ps, ss, ts),
                        prof_p={float(PG[a]): float(Fg[a].min()) for a in range(0, len(PG), 4)},
                        F_s_only_cand={float(SG[b]): float(Fg[list(PG).index(0.0), b, list(TG).index(0.0)]) for b in range(0, len(SG), 5)})
    # (3) F_S / F_S2 optimum: Nelder-Mead on eigh evals, simplex spanning cand (0,0,0) and the F optimum;
    #     box p in [-1,2], s in [-4,4], t in [-4,2] (clip + penalty; F_S unboxed runs off to ℓ -> inf).
    ecache = {}
    LO, HI = np.array([-1, -4, -4.]), np.array([2, 4, 2.])
    def ev(x):
        key = tuple(float(v) for v in np.round(np.clip(x, LO, HI), 4))
        if key not in ecache: ecache[key] = eig_eval(*key)
        return ecache[key]
    def pen(x):
        return 10 * float(np.sum(np.maximum(0, LO - x) + np.maximum(0, x - HI)))
    budget = 50 if d >= 8192 else 120
    xF = np.clip([ps, ss, ts], LO, HI)
    simp = np.array([[0, 0, 0], xF, [0.5, -0.7, 0], [-0.5, 0.5, -0.7]], float)
    if np.linalg.matrix_rank(simp[1:] - simp[0]) < 3: simp[1] = [0.5, 0, 0.7]
    for key in ("FS", "FS2"):
        n0 = len(ecache)
        rr = minimize(lambda x: ev(x)[key] + pen(x), simp[0], method="Nelder-Mead",
                      options=dict(maxfev=budget, xatol=1e-2, fatol=1e-5, initial_simplex=simp))
        xo = np.clip(rr.x, LO, HI)
        e = ev(xo)
        out[key + "_opt"] = dict(p=float(xo[0]), s=float(xo[1]), t=float(xo[2]), l_factor=float(np.exp(xo[1])),
                                 shrink=float(np.exp(xo[2])), val=e[key], nfev=len(ecache) - n0, eig_at_opt=e,
                                 at_bound=bool(np.any(np.isclose(xo, LO, atol=0.02) | np.isclose(xo, HI, atol=0.02))))
    out["sec"] = dict(total=time.time() - t0, load=t_load, per_eigh=t_eig)
    return out


def fmt(o):
    L = o["ladder"]
    s = [f"== {o['name']} {o['side']} d={o['d']} k={o['k']} K/l med={o['K_over_l_median']:.2f} min={o['K_over_l_min']:.2f} "
         f"Dlogcorr={o['Dlogcorr']:.3f} sec={o['sec']['total']:.0f} (eigh {o['sec']['per_eigh']:.1f}s)"]
    for key in ("F", "FS", "FS2", "lmax_over_mean"):
        for nm in ("phi", "cand"):
            s.append(f"   {key:15s} {nm:4s} " + " ".join(f"x{f}={L[f'{nm}_x{f}'][key]:.4f}" for f in LFAC))
    fo = o["F_opt"]
    s.append(f"   F*  p={fo['p']:+.3f} s={fo['s']:+.3f} (ℓx{fo['l_factor']:.3f}) t={fo['t']:+.3f} (shrink {fo['shrink']:.3f}) "
             f"F={fo['F']:.4f} FS@F*={fo['eig_at_opt']['FS']:.4f} edge={fo['at_edge']}")
    for key in ("FS", "FS2"):
        so = o[key + "_opt"]
        s.append(f"   {key}* p={so['p']:+.3f} s={so['s']:+.3f} (ℓx{so['l_factor']:.3f}) t={so['t']:+.3f} (shrink {so['shrink']:.3f}) "
                 f"{key}={so['val']:.4f} F@={so['eig_at_opt']['F']:.4f} bound={so['at_bound']} nfev={so['nfev']}")
    return "\n".join(s)


paths = sorted(glob.glob(os.path.join(DIR, "*.pt")))
if SEL:
    paths = [p for p in paths if any(x in p for x in SEL)]
allres = json.load(open(OUTJ)) if os.path.exists(OUTJ) else []
for p in paths:
    o = run(p)
    allres = [x for x in allres if (x["name"], x["side"]) != (o["name"], o["side"])] + [o]
    json.dump(allres, open(OUTJ, "w"), indent=1)
    print(fmt(o), flush=True)
print("DONE", len(allres))
