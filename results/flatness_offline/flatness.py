"""Offline flatness / edge-proximity / period-2 check of the d-side metric: Φ (D = oiD) vs candidate (D = m).
usage: python flatness.py <blocks dir> <out json> [side substrings...]
Setup copied from results/energy_offline/energy_split.py (same blocks, tracker U, K, ℓ at step 400, same momentum):
  g_t = √r Z_t, m_t = β1 m_{t-1} + (1-β1) g_t from step 200 (m=0), m̂_t = β1 m_t + (1-β1) g_t.
  N^-1/2 = ℓ^-1/2 (I - UUᵀ) + U K^-1/2 Uᵀ; R = N^-1; S = D^-1/2 N^-1/2; Y = S Sᵀ = D^-1/2 R D^-1/2.
  Applied raw step W_t = msign(m̂ S) Sᵀ / ‖msign(m̂ S) Sᵀ‖_F.
  T̂ = mean_{t=200..400} Z_tᵀ Z_t (raw; assumption T̂ ≈ d-side Gauss-Newton H up to a constant).
(i) a = eig(Y^1/2 T̂ Y^1/2) = eig(H̃), H̃ = Sᵀ T̂ S (similar), float64 eigh, full d spectrum.
(ii) ε_t = η/‖m̂_t Y‖_F (Frobenius-matched linear-preconditioned step, η = 0.05 x side share; share unknown -> 1),
     γ = (1-β1)(1+2β1)/(1+β1); report ε γ a over steps 300..400.
(iii) modal coordinate of the unit step on mode i: p_t,i = msign(m̂_t S) v_i / ‖msign(m̂ S) Sᵀ‖_F ∈ R^r
     (= raw unit step W_t projected on the dual vector S^-T v_i); lag-1 autocorrelation over t=300..400, centered per
     (row, mode), pooled over rows; top-5 modes vs 5 median-index modes as reference."""
import glob, json, os, sys, time
import numpy as np
import torch

DIR, OUTJ = sys.argv[1], sys.argv[2]
SEL = sys.argv[3:]
dev = "cuda" if os.environ.get("FLAT_DEV") == "cuda" else "cpu"
B1, T0, ETA = 0.9, 300, 0.05
GAM = (1 - B1) * (1 + 2 * B1) / (1 + B1)


def msign(X):  # r x d, r << d: (X Xᵀ)^-1/2 X in float64
    Xd = X.double()
    e, Q = torch.linalg.eigh(Xd @ Xd.T)
    return ((Q * e.clamp_min(e.max() * 1e-12).rsqrt()) @ Q.T @ Xd).float()


def lag1(P):  # P: (T, r, k) -> per-mode pooled lag-1 autocorr
    P = P - P.mean(0, keepdim=True)
    return ((P[1:] * P[:-1]).sum((0, 1)) / P.square().sum((0, 1))).tolist()


def run(path):
    t0 = time.time()
    rec = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    Z = rec["Z"]
    T, r, d = Z.shape
    steps = np.array(rec["steps"])
    assert np.all(np.diff(steps) == 1) and steps[0] == 200 and steps[-1] == 400, steps[[0, -1]]
    U = torch.linalg.qr(rec["U"].to(dev).double())[0].float()
    K, l = rec["K"].to(dev).float(), rec["l"].to(dev).float()
    Ds = {"phi": rec["D"].to(dev).float(), "cand_m": rec["m"].to(dev).float()}
    for nm, D in Ds.items():
        assert torch.isfinite(D).all() and (D > 0).all(), nm
    That = torch.zeros(d, d, device=dev, dtype=torch.float64)
    for t in range(T):
        zt = Z[t].to(dev).double()
        That += zt.T @ zt
    That /= T
    Kis, lis = K.rsqrt(), l.rsqrt()

    def Nis(X):
        XU = X @ U
        return lis * (X - XU @ U.T) + (XU * Kis) @ U.T

    tl = time.time()
    out = dict(name=rec["name"], side=rec["side"], d=d, r=r, rules={})
    mid = d // 2
    for nm, D in Ds.items():
        Di = D.rsqrt().double()
        M = That * Di[:, None] * Di[None, :]  # D^-1/2 T̂ D^-1/2
        Ud, Kd, ld = U.double(), K.double(), l.double()

        def Nisd(X):
            XU = X @ Ud
            return ld.rsqrt() * (X - XU @ Ud.T) + (XU * Kd.rsqrt()) @ Ud.T

        Ht = Nisd(Nisd(M).T)
        Ht = 0.5 * (Ht + Ht.T)
        a, V = torch.linalg.eigh(Ht)
        a, V = a.flip(0), V.flip(1)
        assert a[-1] > -1e-8 * a[0], (nm, a[-1].item(), a[0].item())
        Vsel = torch.cat([V[:, :5], V[:, mid - 2:mid + 3]], 1).float()
        eps, Ps = [], []
        mom = torch.zeros(r, d, device=dev)
        sr = float(np.sqrt(r))
        for i in range(T):
            g = sr * Z[i].to(dev).float()
            mom.mul_(B1).add_(g, alpha=1 - B1)
            if steps[i] < T0:
                continue
            mh = mom * B1 + (1 - B1) * g
            Di32 = Di.float()
            X = msign(Nis(mh * Di32))  # msign(m̂ S), S = D^-1/2 N^-1/2 acting on rows: m̂ S = Nis(m̂ D^-1/2)
            W = Nis(X) * Di32  # X Sᵀ
            c = 1.0 / W.norm()
            Ps.append((X @ Vsel) * c)
            eps.append((ETA / (Nis(Nis(mh * Di32)) * Di32).norm()).item())
        eps = np.array(eps)
        Ps = torch.stack(Ps)
        an = a.cpu().numpy()
        amax = float(an[0])
        ac = lag1(Ps)
        out["rules"][nm] = dict(
            flat=float(an.var() / np.mean(an ** 2)), mean_a=float(an.mean()), max_a=amax,
            max_over_mean=float(amax / an.mean()), top10=an[:10].tolist(),
            eps_mean=float(eps.mean()), eps_min=float(eps.min()), eps_max=float(eps.max()),
            egamax_mean=float(eps.mean() * GAM * amax), egamax_max=float(eps.max() * GAM * amax),
            egtop10_mean=(eps.mean() * GAM * an[:10]).tolist(),
            ac_top5=ac[:5], ac_mid5=ac[5:], ac_top5_mean=float(np.mean(ac[:5])), ac_mid5_mean=float(np.mean(ac[5:])))
    R = out["rules"]
    out["ratio_egamax_phi_over_cand"] = R["phi"]["egamax_mean"] / R["cand_m"]["egamax_mean"]
    out["sec_load"], out["sec"] = tl - t0, time.time() - t0
    return out


paths = sorted(glob.glob(os.path.join(DIR, "*.pt")))
if SEL:
    paths = [p for p in paths if any(s in p for s in SEL)]
allres = json.load(open(OUTJ)) if os.path.exists(OUTJ) else []
for p in paths:
    o = run(p)
    allres = [x for x in allres if (x["name"], x["side"]) != (o["name"], o["side"])] + [o]
    json.dump(allres, open(OUTJ, "w"), indent=1)
    print(f"== {o['name']} {o['side']} d={o['d']} {o['sec']:.0f}s (load+T {o['sec_load']:.0f}s) "
          f"ratio(εγa_max) Φ/cand={o['ratio_egamax_phi_over_cand']:.3f}")
    for nm, R in o["rules"].items():
        print(f"   {nm:7s} flat={R['flat']:.4f} E[a]={R['mean_a']:.4g} max={R['max_a']:.4g} max/mean={R['max_over_mean']:.1f} "
              f"εγa_max={R['egamax_mean']:.4g} ac_top5={R['ac_top5_mean']:+.3f} ac_mid5={R['ac_mid5_mean']:+.3f}", flush=True)
print("DONE", len(allres))
