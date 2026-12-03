"""P1-P3 from gpu_pass.pt (CPU). Symbols as in PREDICTIONS.md.

Per side: τ̄ = tr T1/d; c_T = AM(q)/(q_max τ̄) converts D = q̃/q_max units to T units (D_T = q̃ τ̄/AM(q): q rescaled
so its mean matches mean diag T1); y_T = c_T y; θ_j = 1/(c_T invD_j) = 1/Σ_i v_ji²/D_T,i; HM = HM(D_T).
θ_fit: weighted fit of log y_T against −log(τ + θ) + const, equal weight per log10(τ/τ̄) bin (edges of
results/ckpt_signal/theta_origin.py), τ > 0 only.
Tail set: f_j < ½. Head set: f_j > 0.9.
# SPLIT: v_j, τ_j from T1; the head-scale cross-fit uses T2 (gpu_pass.py). θ_fit and θ_j use the same directions
# (both are functions of polon's stored state along T1's eigenvectors; no direction is selected on the quantity tested).
usage: python analyze.py <gpu_pass.pt>
"""
import sys

import numpy as np
import torch
from scipy.optimize import minimize_scalar

o = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
edges = np.array([-np.inf, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, np.inf])
qq = lambda a: f"{np.nanmedian(a):.3g} [{np.nanquantile(a, .1):.3g}, {np.nanquantile(a, .9):.3g}]"


def wts(x):
    b = np.digitize(np.log10(x), edges) - 1; w = np.zeros_like(x)
    for q_ in np.unique(b):
        w[b == q_] = 1.0 / (b == q_).sum()
    return w


def wrms(r, w):
    r = r - np.sum(w * r) / w.sum()
    return np.sqrt((w * r * r).sum() / w.sum())


rows = []
for key, s in o["sides"].items():
    d, k = s["d"], s["k"]
    tau, y, f, invD = s["tau"], s["y"], s["f"], s["invD"]
    q, qt = s["q"], s["qt"]
    tbar = s["diagT1"].mean()
    cT = q.mean() / (q.max() * tbar)
    yT = cT * y
    thj = 1.0 / (cT * invD)
    DT = qt * tbar / q.mean()
    hm = 1.0 / np.mean(1.0 / DT)
    ok = tau > 0
    t_, y_, f_, th_ = tau[ok], yT[ok], f[ok], thj[ok]
    x = t_ / tbar; w = wts(x); ly = np.log(y_)
    g = lambda lt: wrms(ly + np.log(x + 10 ** lt), w)
    lt = minimize_scalar(g, bounds=(-5, 1), method="bounded").x
    th_fit = 10 ** lt * tbar
    rms_a = g(lt)
    tail, head = f_ < 0.5, f_ > 0.9
    # two-piece models (T units, free overall scale through wrms)
    yb = np.where(f_ >= 0.5, 1 / t_, 1 / th_)
    yb_hm = np.where(f_ >= 0.5, 1 / t_, 1 / hm)
    yc = f_ / t_ + (1 - f_) / th_
    rms_b, rms_bhm, rms_c = wrms(ly - np.log(yb), w), wrms(ly - np.log(yb_hm), w), wrms(ly - np.log(yc), w)
    # boundary: eigen-rank (descending τ) where the running mean of f (window 32) first drops below ½
    order = np.argsort(-tau)
    fr = np.convolve(f[order], np.ones(32), mode="same") / np.convolve(np.ones(d), np.ones(32), mode="same")
    below = np.nonzero(fr < 0.5)[0]
    r_c = int(below[0]) + 1 if below.size else d
    # cross-fit scale of the stored head eigenvalues K against T2 (T units)
    Kx = s["K"] / (cT * s["kx"])
    ordK = np.argsort(-s["K"])
    rows.append(dict(
        key=key, d=d, k=k, tbar=tbar, hm=hm, th_fit=th_fit, rms_a=rms_a, rms_b=rms_b, rms_bhm=rms_bhm, rms_c=rms_c,
        th_tail=np.median(th_[tail]) if tail.any() else np.nan,
        th_tail_ratio=np.median(th_[tail] / hm) if tail.any() else np.nan,
        th_near=np.median(th_[(t_ > th_fit / 3) & (t_ < 3 * th_fit)]) if ((t_ > th_fit / 3) & (t_ < 3 * th_fit)).any() else np.nan,
        pr_tail=np.median(s["pr"][ok][tail]), corr_tail=np.median(s["corr"][ok][tail]),
        head_yt=np.median(y_[head] * t_[head]) if head.any() else np.nan, n_head09=int(head.sum()),
        frac_head=np.mean(f_ > 0.5), n_head=int((f > 0.5).sum()), n_tau_gt_th=int((tau > th_fit).sum()), r_c=r_c,
        kx_top=np.median(Kx[ordK[:8]]), kx_mid=np.median(Kx[ordK[k // 2:]]),
        tail_share=np.median((s["ytail"] / y)[ok][tail]), split_err=s["split_err"]))

R = {k_: np.array([r[k_] for r in rows]) for k_ in rows[0] if k_ != "key"}
n = len(rows)
print(f"{n} sides, δ = {o['delta']}, n batches per half = {o['n']}; max relative error of head+tail split vs direct y: "
      f"{R['split_err'].max():.1e}")
print("\nP1. Each cell: median over sides [q10, q90]. θ_j/HM: per side, median over tail directions (f<½) of θ_j/HM(D_T).")
print(f"  θ_fit/τ̄ (fit on T1 eigenbasis)        {qq(R['th_fit'] / R['tbar'])}")
print(f"  HM(D_T)/τ̄                             {qq(R['hm'] / R['tbar'])}")
print(f"  θ_fit/HM                               {qq(R['th_fit'] / R['hm'])}")
print(f"  tail θ_j/HM                            {qq(R['th_tail_ratio'])}")
print(f"  tail participation ratio 1/(dΣv⁴)      {qq(R['pr_tail'])}   (Gaussian random vector: 1/3)")
print(f"  tail corr_i(v_ji², 1/q̃_i)              {qq(R['corr_tail'])}")
print(f"  tail share of y (ytail/y), tail dirs   {qq(R['tail_share'])}")
lf = np.log(R["th_fit"])
v0 = np.var(lf - np.log(R["hm"]))
for nm in ("th_tail", "th_near"):
    v1 = np.var(lf - np.log(R[nm]))
    rc = np.corrcoef(np.argsort(np.argsort(R["th_fit"])), np.argsort(np.argsort(R[nm])))[0, 1]
    print(f"  scatter of log θ_fit about {nm:7s}: var {v1:.3f} vs about HM {v0:.3f} -> explained {1 - v1 / v0:+.2f}; "
          f"median θ_fit/{nm} {np.median(R['th_fit'] / R[nm]):.3g}; rank corr {rc:.2f}")
rc0 = np.corrcoef(np.argsort(np.argsort(R["th_fit"])), np.argsort(np.argsort(R["hm"])))[0, 1]
print(f"  rank corr(θ_fit, HM) over sides {rc0:.2f}")
print("\nP2. Per d: median over sides [q10, q90]. head yτ: median over directions with f>0.9 of y_T τ (1 = gain 1/τ in T units).")
print("  r_c: eigen-rank (by descending τ) where the running mean of f (window 32) first drops below ½.")
for dd in sorted(set(R["d"])):
    m = R["d"] == dd
    print(f"  d={dd} (n={m.sum()}, k={int(np.median(R['k'][m]))}): head yτ {qq(R['head_yt'][m])} (dirs with f>0.9: "
          f"{qq(R['n_head09'][m])}); frac f>½ {qq(R['frac_head'][m])} (k/d {np.median(R['k'][m]) / dd:.3f}); "
          f"#f>½ / k {qq(R['n_head'][m] / R['k'][m])}; r_c/k {qq(R['r_c'][m] / R['k'][m])}; "
          f"#(τ>θ_fit)/k {qq(R['n_tau_gt_th'][m] / R['k'][m])}; K/K_xfit top8 {qq(R['kx_top'][m])}, "
          f"ranks k/2..k {qq(R['kx_mid'][m])}")
print("\nP3. rms of log y (bin-weighted, free overall scale), median over sides [q10, q90]:")
for nm, lab in (("rms_a", "(a) (τ+θ)⁻¹, θ fitted"), ("rms_b", "(b) two-piece 1/τ | 1/θ_j, no θ"),
                ("rms_bhm", "(b') two-piece 1/τ | 1/HM, no θ"), ("rms_c", "(c) f/τ + (1−f)/θ_j, no θ")):
    print(f"  {lab:34s} {qq(R[nm])}   ratio to (a) {qq(R[nm] / R['rms_a'])}; sides below (a) {np.mean(R[nm] <= R['rms_a']):.2f}")
torch.save(rows, sys.argv[1].replace(".pt", "_rows.pt"))
print("ANALYZE_OK")
