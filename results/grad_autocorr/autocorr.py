"""Lag-k autocorrelation of the tracker's gradient rows along the trajectory (offline, saved blocks).
usage: python autocorr.py <blocks dir> <out json>
Z_t (r, d): the sketch rows of step t (Z = Kᵀg/√r, ZᵀZ = gᵀC⁻¹g/r), from results/snr_dir/blocks.
For a window W of steps and lag k, pairs (t, t+k) with both in W:
  c_k = Σ_pairs ⟨ΠZ_t, ΠZ_{t+k}⟩_F / Σ_pairs ½(‖ΠZ_t‖² + ‖ΠZ_{t+k}‖²)
      = tr(Π mean sym(Z_tᵀZ_{t+k}) Π) / tr(Π mean ZᵀZ Π)   (d-side projector Π)
Subspaces: all (raw); top16 = T̂'s top-16 eigenvectors, T̂ = mean_W Z_tᵀZ_t (raw coords; in-sample basis, plus a
cross-fit version with the basis from the OTHER half for the 200-300 / 300-400 windows); in whitened coords
Z̃ = Z D^-1/2 (D = tracker oiD at step 400): allw, spanU (U orthonormalized), compU (I - UUᵀ).
Also: cos_k = mean ⟨Z_t, Z_{t+k}⟩/(‖Z_t‖‖Z_{t+k}‖) (matrix cosine; Frobenius over r and d),
mean share m = ‖mean_W Z_t‖² / mean_W ‖Z_t‖² and alternating share a = ‖mean_W (-1)^t Z_t‖² / mean_W ‖Z_t‖²
(pure noise: both ≈ 1/|W|; persistent mean: m ≈ c_1; period-2 flip: a large), per-direction c_1 along T̂'s top 16.
CI: block bootstrap over t (block 10, 400 reps) of c_1 for each subspace (full window)."""
import glob, json, os, sys
import numpy as np
import torch

DIR, OUTJ = sys.argv[1], sys.argv[2]
dev = torch.device("cuda" if os.environ.get("AC_DEV", "cuda") == "cuda" and torch.cuda.is_available() else "cpu")
LAGS = (1, 2, 3, 5, 10)
RNG = np.random.default_rng(0)


def series(P):
    """P (T, r, m): per-t energy e (T,), lag-k inner products {k: (T-k,)}, and per-t norms."""
    F = P.reshape(P.shape[0], -1)
    e = F.square().sum(1)
    x = {k: (F[:-k] * F[k:]).sum(1) for k in LAGS}
    return e, x


def ck(e, x, k):
    return (x[k].sum() / (0.5 * (e[:-k] + e[k:])).sum()).item()


def boot_c1(e, x, nb=400, bl=10):
    e, x1 = e.cpu().numpy(), x[1].cpu().numpy()
    den = 0.5 * (e[:-1] + e[1:])
    n = len(x1); nblk = int(np.ceil(n / bl)); out = []
    for _ in range(nb):
        st = RNG.integers(0, n - bl + 1, nblk)
        ix = (st[:, None] + np.arange(bl)[None]).ravel()[:n]
        out.append(x1[ix].sum() / den[ix].sum())
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def topv(Z, m=16):
    F = Z.reshape(-1, Z.shape[-1])
    lam, V = torch.linalg.eigh((F.T @ F).double())
    return V.flip(1)[:, :m].float(), lam.flip(0)


def window_stats(Z, Zw, U, V16):
    """Z, Zw (T, r, d) raw / whitened rows of one window; U (d, k) orthonormal in whitened coords."""
    out = {}
    T = Z.shape[0]
    PU = Zw @ U                                        # (T, r, k)
    subs = {"all": series(Z), "top16": series(Z @ V16), "allw": series(Zw), "spanU": series(PU)}
    ew, xw = subs["allw"]; eu, xu = subs["spanU"]
    subs["compU"] = (ew - eu, {k: xw[k] - xu[k] for k in LAGS})
    for nm, (e, x) in subs.items():
        out[nm] = {f"c{k}": ck(e, x, k) for k in LAGS}
    F = Z.reshape(T, -1); nrm = F.norm(dim=1)
    out["cos"] = {f"cos{k}": ((F[:-k] * F[k:]).sum(1) / (nrm[:-k] * nrm[k:])).mean().item() for k in (1, 2, 3)}
    sgn = torch.where(torch.arange(T, device=Z.device) % 2 == 0, 1.0, -1.0)[:, None]
    den = nrm.square().mean()
    out["mean_share"] = (F.mean(0).square().sum() / den).item()
    out["alt_share"] = ((F * sgn).mean(0).square().sum() / den).item()
    out["noise_ref"] = 1.0 / T
    P = Z @ V16                                        # per-direction c_1 along T̂'s top 16
    a = P.square().sum(1); c = (P[:-1] * P[1:]).sum(1)
    out["perdir_c1_top16"] = (c.sum(0) / (0.5 * (a[:-1] + a[1:])).sum(0)).tolist()
    return out, subs


def analyze(path):
    rec = torch.load(path, weights_only=False)
    steps = np.array(rec["steps"]); assert np.all(np.diff(steps) == 1)
    Z = rec["Z"].to(dev, torch.float32)
    D = rec["D"].to(dev).float(); assert torch.isfinite(D).all() and (D > 0).all()
    Zw = Z * D.rsqrt()
    U = torch.linalg.qr(rec["U"].to(dev).double())[0].float()
    T = Z.shape[0]
    wins = {"200-400": slice(0, T), "200-300": slice(0, 101), "300-400": slice(100, T)}
    res = {"name": rec["name"], "side": rec["side"], "d": Z.shape[-1], "k": U.shape[1], "T": T, "win": {}}
    for wn, sl in wins.items():
        V16, lam = topv(Z[sl])
        st, subs = window_stats(Z[sl], Zw[sl], U, V16)
        st["top16_trace_share"] = (lam[:16].sum() / lam.sum()).item()
        if wn == "200-400":
            st["c1_ci"] = {nm: boot_c1(*subs[nm]) for nm in subs}
        else:                                          # cross-fit: top16 basis from the other half
            other = wins["300-400" if wn == "200-300" else "200-300"]
            Vx, _ = topv(Z[other])
            e, x = series(Z[sl] @ Vx)
            st["top16_xfit"] = {f"c{k}": ck(e, x, k) for k in LAGS}
        res["win"][wn] = st
    del Z, Zw
    return res


res = []
for p in sorted(glob.glob(os.path.join(DIR, "*.pt"))):
    o = analyze(p); res.append(o)
    w = o["win"]["200-400"]
    print(f"== {o['name']} {o['side']} d={o['d']}  mean_share={w['mean_share']:.4f} alt_share={w['alt_share']:.4f} "
          f"(noise 1/T={w['noise_ref']:.4f})  cos1={w['cos']['cos1']:.4f}", flush=True)
    for nm in ("all", "top16", "allw", "spanU", "compU"):
        print(f"   {nm:6s} " + " ".join(f"c{k}={w[nm][f'c{k}']:+.4f}" for k in LAGS)
              + f"  c1 CI {w['c1_ci'][nm][0]:+.4f},{w['c1_ci'][nm][1]:+.4f}", flush=True)
    json.dump(res, open(OUTJ, "w"), indent=1)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
print("AUTOCORR_DONE", len(res))
