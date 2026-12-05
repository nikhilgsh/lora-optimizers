"""Central-flows (2410.24206 §5.3.1, eq. 35 / Prop. 7) objective for d-side metrics Y on the saved snr_dir blocks.
usage: python cf35.py <blocks dir> <out json> [--T_dir DIR] [side substrings...]
  --T_dir: optional dir with <block basename>.pt holding the d×d curvature stand-in (tensor or {"T": tensor}) in the
           same raw coords; default T̂ = mean_t Z_tᵀZ_t over the block (steps 200..400). Ŝ always from the blocks.
RMSProp eq. 35: P* = argmin tr(P) + η⁻²‖∇L‖²_{P⁻¹} s.t. H ⪯ 2P. Our step ∝ msign(m̂Y^½)Y^½, P := c·Y⁻¹.
Substitution: ‖∇L‖²_{P⁻¹} = tr(P⁻¹ ḡᵀḡ) -> tr(P⁻¹ Ŝ), Ŝ = mean_t sym(Z_tᵀZ_{t+1}) (signal second moment, noise-free
  under independent noise); H -> T̂ (GN stand-in).
  J(c) = c·tr(Y⁻¹) + tr(YŜ)/(η²c); c* = sqrt(tr YŜ / tr Y⁻¹)/η; J* = 2 sqrt(ρ)/η, ρ(Y) = tr(Y⁻¹)·tr(YŜ)  (scale-free).
  Stability at c*: H ⪯ 2c*Y⁻¹ ⇔ λ_A := λmax(Y^½ T̂ Y^½) ≤ 2c*. Violation factor v = λ_A/(2c*) = η·σ,
  σ(Y) = λ_A·sqrt(tr Y⁻¹ / tr YŜ)/2 (per unit η; T̂↔H and η constants unknown -> only ratios across Y identified).
  η→∞ (EoS, constraint binds, c = λ_A/2): J -> (λ_A/2)tr(Y⁻¹); scale-free ρ∞(Y) = λ_A·tr(Y⁻¹)  ("first term only").
Family: D_p = m^(1-p) oiD^p (p=0 cand, p=1 Φ), ℓ' = ℓe^s, K fixed. Y = D^-½[(1/ℓ')(I-UUᵀ) + U K⁻¹ Uᵀ]D^-½.
  tr Y⁻¹ = Σ_i D_i[ℓ'(1-‖U_i‖²) + Σ_j K_j U_ij²];  tr YŜ = tr(S̃)/ℓ' + Σ_j (1/K_j - 1/ℓ') u_jᵀS̃u_j, S̃ = D^-½ŜD^-½.
  λ_A = λmax(G T̂ Gᵀ), G = N'^-½ D^-½ (eigvalsh for d ≤ 2048, Lanczos-free power iteration + Rayleigh otherwise)."""
import glob, json, os, sys, time
import numpy as np
import torch
from scipy.optimize import minimize

args = sys.argv[1:]
TDIR = None
if "--T_dir" in args:
    i = args.index("--T_dir"); TDIR = args[i + 1]; del args[i:i + 2]
DIR, OUTJ, SEL = args[0], args[1], args[2:]
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
LFAC = [0.5, 1.0, 2.0]
PG = np.round(np.arange(-1, 2.0001, 0.05), 4)
SG = np.round(np.arange(-4, 4.0001, 0.05), 4)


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
    del Z, Sx
    Tsrc = "blocks_mean_ZtZ"
    if TDIR:
        tp = os.path.join(TDIR, os.path.basename(path))
        x = torch.load(tp, weights_only=False, map_location="cpu")
        That = (x["T"] if isinstance(x, dict) else x).to(dev).float(); Tsrc = tp
        assert That.shape == (d, d)
    sc = That.diagonal().mean(); That = That / sc; Shat = Shat / sc     # common unit; ρ ratios unaffected
    U = torch.linalg.qr(rec["U"].to(dev).double())[0]
    k = U.shape[1]
    K, l = rec["K"].to(dev).double(), float(rec["l"])
    Dphi, m = rec["D"].to(dev).double(), rec["m"].to(dev).double()
    assert (K > 0).all() and (Dphi > 0).all() and (m > 0).all()
    lm, lphi = m.log(), Dphi.log()
    U2 = U.square()                                   # (d,k)
    Sd = Shat.double()
    S_eig = torch.linalg.eigvalsh(Sd)
    t_load = time.time() - t0

    def Dp(p):
        x = (1 - p) * lm + p * lphi
        return (x - x.mean()).exp()

    def sstats(p):
        D = Dp(p)
        Di = D.rsqrt()
        St = Di[:, None] * Sd * Di[None]
        return dict(D=D, trD_free=(D * (1 - U2.sum(1))).sum(), DK=(D[:, None] * U2 * K[None]).sum(),
                    trS=St.diagonal().sum(), uSu=((St @ U) * U).sum(0))

    def rho(st, s):
        """vectorized over s; ℓ' = ℓ e^s."""
        lp = l * np.exp(np.asarray(s, float))
        lpt = torch.as_tensor(lp, device=dev, dtype=torch.float64)
        trYi = lpt * st["trD_free"] + st["DK"]
        trYS = st["trS"] / lpt + ((1 / K)[None] - 1 / lpt[:, None]) @ st["uSu"] if lpt.ndim else \
            st["trS"] / lpt + ((1 / K - 1 / lpt) * st["uSu"]).sum()
        return trYi, trYS

    def lam_A(p, s, v0=None):
        D = Dp(p).float(); lp = l * np.exp(s)
        Di = D.rsqrt(); Uf = U.float()
        c = (K.float().rsqrt() - lp ** -0.5)
        def G(X):   # N'^-½ applied on the left of a (d, n) block
            return lp ** -0.5 * X + Uf @ (c[:, None] * (Uf.T @ X))
        if d <= 2048:
            M = Di[:, None] * That * Di[None]
            M = G(G(M).T).T; M = 0.5 * (M + M.T)
            return torch.linalg.eigvalsh(M.double())[-1].item(), None
        M = Di[:, None] * That * Di[None]
        M = G(G(M).T).T; M = 0.5 * (M + M.T)
        v = torch.ones(d, 1, device=dev) if v0 is None else v0
        for _ in range(60):
            v = M @ v; v = v / v.norm()
        lam = (v.T @ M @ v).item()
        return lam, v

    def evalY(p, s, v0=None):
        st = sstats(p)
        a, b = rho(st, s)
        a, b = a.item(), b.item()
        lA, v = lam_A(p, s, v0)
        return dict(trYi=a, trYS=b, rho=a * b, lamA=lA, rho_inf=lA * a, sigma=lA * np.sqrt(a / max(b, 1e-300)) / 2), v

    out = dict(name=rec["name"], side=rec["side"], d=d, k=k, l=l, T_source=Tsrc,
               S_min_eig_over_max=float(S_eig[0] / S_eig[-1]), S_neg_mass=float(S_eig.clamp_max(0).abs().sum() / S_eig.abs().sum()))
    lad, v0 = {}, None
    for nm, p in (("phi", 1.0), ("cand", 0.0)):
        for f in LFAC:
            e, v0 = evalY(p, np.log(f), v0)
            lad[f"{nm}_x{f}"] = e
    out["ladder"] = lad
    # unconstrained ρ minimizer over (p, s): closed-form grid + Nelder-Mead
    G_ = np.zeros((len(PG), len(SG)))
    cache = {}
    for i, p in enumerate(PG):
        st = sstats(p); cache[float(p)] = st
        a, b = rho(st, SG)
        G_[i] = (a * b).cpu().numpy()
    G_ = np.where(np.isfinite(G_) & (G_ > 0), G_, np.inf)
    i, j = np.unravel_index(np.argmin(G_), G_.shape)
    def fobj(x):
        p = float(np.clip(x[0], -1, 2)); st = sstats(p)
        a, b = rho(st, float(np.clip(x[1], -4, 4)))
        val = (a * b).item()
        return (val if val > 0 else 1e30) * (1 + 10 * (max(0, abs(x[0] - 0.5) - 1.5) + max(0, abs(x[1]) - 4)))
    res = minimize(fobj, [PG[i], SG[j]], method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-9, maxfev=300))
    po, so = float(np.clip(res.x[0], -1, 2)), float(np.clip(res.x[1], -4, 4))
    eo, _ = evalY(po, so, v0)
    out["rho_opt"] = dict(p=po, s=so, l_factor=float(np.exp(so)), rho=float(res.fun), at_edge=dict(p=bool(i in (0, len(PG) - 1)), s=bool(j in (0, len(SG) - 1))),
                          eval=eo, prof_p={float(PG[a]): float(G_[a].min()) for a in range(0, len(PG), 4)},
                          argmin_s_at_p={float(PG[a]): float(SG[np.argmin(G_[a])]) for a in (list(PG).index(0.0), list(PG).index(1.0))})
    # ρ∞ minimizer (needs λ_A): Nelder-Mead from cand, box p∈[-1,2], s∈[-4,4]
    ec = {}
    def finf(x):
        xx = (round(float(np.clip(x[0], -1, 2)), 4), round(float(np.clip(x[1], -4, 4)), 4))
        if xx not in ec: ec[xx] = evalY(*xx, v0)[0]
        return ec[xx]["rho_inf"] * (1 + 10 * (max(0, abs(x[0] - 0.5) - 1.5) + max(0, abs(x[1]) - 4)))
    rr = minimize(finf, [0.0, 0.0], method="Nelder-Mead",
                  options=dict(maxfev=60 if d >= 8192 else 150, xatol=1e-2, fatol=1e-6, initial_simplex=[[0, 0], [1, 0], [0.5, 0.7]]))
    pi_, si_ = float(np.clip(rr.x[0], -1, 2)), float(np.clip(rr.x[1], -4, 4))
    out["rho_inf_opt"] = dict(p=pi_, s=si_, l_factor=float(np.exp(si_)), eval=evalY(pi_, si_, v0)[0], nfev=len(ec))
    out["sec"] = dict(total=time.time() - t0, load=t_load)
    return out


def fmt(o):
    L = o["ladder"]
    s = [f"== {o['name']} {o['side']} d={o['d']} k={o['k']} S neg-mass={o['S_neg_mass']:.3f} sec={o['sec']['total']:.0f} T={o['T_source']}"]
    ref = L["phi_x1.0"]
    for key in ("rho", "rho_inf", "sigma"):
        for nm in ("phi", "cand"):
            s.append(f"   {key:8s}/Φx1 {nm:4s} " + " ".join(f"x{f}={L[f'{nm}_x{f}'][key] / ref[key]:.4f}" for f in LFAC))
    ro, ri = o["rho_opt"], o["rho_inf_opt"]
    s.append(f"   ρ*  p={ro['p']:+.3f} s={ro['s']:+.3f} (ℓx{ro['l_factor']:.3f}) ρ*/ρΦ={ro['rho'] / ref['rho']:.4f} σ*/σΦ={ro['eval']['sigma'] / ref['sigma']:.3f} edge={ro['at_edge']}")
    s.append(f"   ρ∞* p={ri['p']:+.3f} s={ri['s']:+.3f} (ℓx{ri['l_factor']:.3f}) ρ∞*/ρ∞Φ={ri['eval']['rho_inf'] / ref['rho_inf']:.4f} nfev={ri['nfev']}")
    return "\n".join(s)


if __name__ == "__main__":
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
