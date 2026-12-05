"""Per-direction gradient SNR in the oi tracker's whitened metric (CPU float64).
usage: python analyze.py <blocks dir> <out json>
Per side: Z̃_t = Z_t D^-1/2 (D = tracker's oiD at the last step), T̂ = mean_t Z̃_tᵀZ̃_t (all T blocks),
Ŝ = mean over consecutive pairs of sym(Z̃_tᵀZ̃_{t+1}). Eigenvectors v_i of T̂ (descending λ):
λ_i = v_iᵀT̂v_i, s_i = v_iᵀŜv_i, σ²_i = λ_i − s_i, SNR_i = s_i/σ²_i, L0_i = s_i/λ_i.
Bands: top k (k = tracker rank) then complement quartiles by λ (C1 highest ... C4 lowest).
Block bootstrap over pairs (block length 10, 1000 reps) at fixed basis. Cross-fit: basis from the first half of
blocks, statistics from the pairs of the second half."""
import glob, json, os, sys
import numpy as np
import torch

torch.set_num_threads(int(os.environ.get("NT", "8")))
DIR, OUTJ = sys.argv[1], sys.argv[2]
RNG = np.random.default_rng(0)
NB, BL = 1000, 10


def bands(d, k):
    q = np.array_split(np.arange(k, d), 4)
    return {"topk": np.arange(k), "C1": q[0], "C2": q[1], "C3": q[2], "C4": q[3]}


def band_stats(lam, s, B):
    sig = lam - s
    out = {}
    tot_s, tot_l0 = s.sum(), (s / lam).sum()
    for nm, ix in B.items():
        out[nm] = dict(n=len(ix), lam_mean=lam[ix].mean(), snr_mean=(s[ix] / sig[ix]).mean(),
                       snr_ratio=s[ix].sum() / sig[ix].sum(), l0_mean=(s[ix] / lam[ix]).mean(),
                       share_s=s[ix].sum() / tot_s, share_l0=(s[ix] / lam[ix]).sum() / tot_l0,
                       frac_neg=(s[ix] < 0).mean())
    return out


def per_step(Zt, V):
    """a (T, d) = ‖Z̃_t v_i‖², c (T-1, d) = (Z̃_t v_i)·(Z̃_{t+1} v_i), c2 lag 2."""
    P = torch.einsum("trd,de->tre", Zt, V)
    a = P.square().sum(1)
    c = (P[:-1] * P[1:]).sum(1)
    c2 = (P[:-2] * P[2:]).sum(1)
    return a.numpy(), c.numpy(), c2.numpy()


def analyze(path):
    rec = torch.load(path, weights_only=False)
    Z = rec["Z"].double()
    T, r, d = Z.shape
    steps = np.array(rec["steps"])
    assert np.all(np.diff(steps) == 1), f"non-consecutive steps {steps[:5]}..."
    D = rec["D"].double()
    assert torch.isfinite(D).all() and (D > 0).all()
    Zt = Z * D.rsqrt()
    U = torch.linalg.qr(rec["U"].double())[0]
    k = U.shape[1]
    F = Zt.reshape(T * r, d)
    That = F.T @ F / T
    Sx = Zt[:-1].reshape(-1, d).T @ Zt[1:].reshape(-1, d) / (T - 1)
    Shat = 0.5 * (Sx + Sx.T)
    lam, V = torch.linalg.eigh(That)
    lam, V = lam.flip(0), V.flip(1)
    a, c, c2 = per_step(Zt, V)
    lam_i, s_i, s2_i = a.mean(0), c.mean(0), c2.mean(0)
    B = bands(d, k)
    point = band_stats(lam_i, s_i, B)
    # lag-2 robustness: share of signal energy per band from the lag-2 cross moment
    for nm, ix in B.items():
        point[nm]["share_s_lag2"] = s2_i[ix].sum() / s2_i.sum()
    # block bootstrap over pair index t (λ from a_t at the same t)
    npair = T - 1
    nblk = int(np.ceil(npair / BL))
    reps = []
    for _ in range(NB):
        st = RNG.integers(0, npair - BL + 1, nblk)
        idx = (st[:, None] + np.arange(BL)[None]).ravel()[:npair]
        reps.append(band_stats(a[idx].mean(0), c[idx].mean(0), B))
    ci = {nm: {m: [float(np.percentile([rp[nm][m] for rp in reps], 2.5)),
                   float(np.percentile([rp[nm][m] for rp in reps], 97.5))]
               for m in ("snr_mean", "snr_ratio", "l0_mean", "share_s", "share_l0")} for nm in B}
    # cross-fit: basis from blocks [0, T/2), statistics from pairs within [T/2, T)
    h = T // 2
    F1 = Zt[:h].reshape(-1, d)
    lam1, V1 = torch.linalg.eigh(F1.T @ F1 / h)
    V1 = V1.flip(1)
    a2, c2b, _ = per_step(Zt[h:], V1)
    order = np.argsort(-a2.mean(0))       # bands by the held-out λ would re-select; keep the first-half order
    xfit = band_stats(a2.mean(0), c2b.mean(0), B)
    # tracker's span vs T̂'s top-k and vs the signal
    VK = V[:, :k]
    cos_TU = torch.linalg.svdvals(U.T @ VK)
    ls, W = torch.linalg.eigh(Shat)
    ls, W = ls.flip(0), W.flip(1)
    pos = ls.clamp_min(0)
    sig = {}
    for m in (8, 32, 128):
        cs = torch.linalg.svdvals(U.T @ W[:, :m])
        csT = torch.linalg.svdvals(VK.T @ W[:, :m])
        sig[f"top{m}"] = dict(cos_U_mean=cs.square().mean().item(), cos_U_min=cs.min().item(),
                              cos_topkT_mean=csT.square().mean().item(),
                              frac_pos_trace=(pos[:m].sum() / pos.sum()).item())
    PU = U @ U.T
    trS = torch.trace(Shat).item()
    out = dict(name=rec["name"], side=rec["side"], d=d, k=k, T=T, steps=[int(steps[0]), int(steps[-1])],
               lam_sum=float(lam_i.sum()), s_sum=float(s_i.sum()), snr_global=float(s_i.sum() / (lam_i - s_i).sum()),
               frac_s_neg=float((s_i < 0).mean()), frac_S_eig_neg=float((ls < 0).float().mean()),
               S_neg_trace_over_pos=float((-ls.clamp_max(0)).sum() / pos.sum()),
               trS_in_spanU=float(torch.trace(PU @ Shat).item() / trS), trT_in_spanU=float(torch.trace(PU @ That).item()
                                                                                          / torch.trace(That).item()),
               trS_in_topkT=float(s_i[:k].sum() / s_i.sum()), random_subspace=k / d,
               cos_spanU_topkT_mean=float(cos_TU.square().mean()),
               point={b: {m: float(v) for m, v in st.items()} for b, st in point.items()}, ci=ci,
               xfit={b: {m: float(v) for m, v in st.items()} for b, st in xfit.items()}, signal_subspace=sig)
    return out


res = []
for p in sorted(glob.glob(os.path.join(DIR, "*.pt"))):
    o = analyze(p)
    res.append(o)
    print(f"== {o['name']} {o['side']} d={o['d']} k={o['k']} T={o['T']} global SNR={o['snr_global']:.3g} "
          f"frac s<0={o['frac_s_neg']:.2f} trS in span(U)={o['trS_in_spanU']:.3f} (random {o['random_subspace']:.3f}) "
          f"trT in span(U)={o['trT_in_spanU']:.3f}", flush=True)
    for b, st in o["point"].items():
        ci = o["ci"][b]
        print(f"  {b:5s} n={int(st['n']):5d} λ̄={st['lam_mean']:.3g} SNRratio={st['snr_ratio']:.3g} "
              f"[{ci['snr_ratio'][0]:.3g},{ci['snr_ratio'][1]:.3g}] SNRmean={st['snr_mean']:.3g} "
              f"L0mean={st['l0_mean']:.3g} shareS={st['share_s']:.3f} [{ci['share_s'][0]:.3f},{ci['share_s'][1]:.3f}] "
              f"shareL0={st['share_l0']:.3f} [{ci['share_l0'][0]:.3f},{ci['share_l0'][1]:.3f}] "
              f"fneg={st['frac_neg']:.2f} lag2shareS={st['share_s_lag2']:.3f} | xfit SNRratio={o['xfit'][b]['snr_ratio']:.3g} "
              f"shareL0={o['xfit'][b]['share_l0']:.3f}", flush=True)
    print("  signal subspace:", {m: {kk: round(v, 3) for kk, v in x.items()} for m, x in o["signal_subspace"].items()})
    json.dump(res, open(OUTJ, "w"), indent=1)
print("ANALYSIS_DONE", len(res))
