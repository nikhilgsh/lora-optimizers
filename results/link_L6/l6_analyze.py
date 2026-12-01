"""L6 read-out (CPU, seconds): off-diagonal mass of the own-side GN block in T's eigenbasis, and the θ_fam shift.

Input: l6_nla.py's <prefix>.pt (per side: the m x m own block H on m band directions picked uniformly over the band
B = {τ ∈ [θ_fam/9, 9θ_fam]}, per eval context, from nlalib NetworkGN.grams). ρ_ij := H_ij/√(H_ii H_jj).
  frob_blk     ‖offdiag‖_F/‖diag‖_F on the block
  frob_blk_xc  the same from the product of two independent context halves, Σ off¹·off² / Σ diag¹·diag²: the part of
               the off-diagonal that is not eval-sample noise (can be ≤ 0, reported as 0)
  frob_band    band estimate: uniform sampling makes Σ_offdiag scale as |B|(|B|-1)/(m(m-1)) and Σ_diag as |B|/m,
               so frob_band = frob_blk √((|B|-1)/(m-1)); likewise frob_band_xc
  rowmass_B    Σ_{i∈B∖j} ρ_ij², estimated as the block mean of Σ_{i≠j} ρ_ij² times (|B|-1)/(m-1); raw and xc
  maxrho       max |ρ_ij| on the block; lmin = smallest eigenvalue of the block ρ
θ shift (theta_derivation.md (1)-(3), χ = 1, L1 diagonal κ_j = τ_j/c_T, σ̄ = 4e-4): with κ = D^½(I+ρ)D^½ the noise
is still independent across e_j (T diagonal), so off-diagonals act at second order and the second-order loss change
is a sum over pairs. Each block pair is solved exactly as a 2x2 mode problem (M = 2S Y^½ κ Y^½; signal x₀ = κ⁻¹ s,
random-sign s_j² = σ̄τ_j; noise Y^½ N Y^½), and ΔL(θ) = |B|(|B|-1)/(m(m-1)) Σ_{block pairs} ΔL_pair; pairs with an
index outside B are not measured. θ_H = argmin L_diag + ΔL, θ_diag = argmin L_diag (= θ_fam of (9), checked).
Variants: raw ρ, and ρ shrunk by √(xc share) (noise-corrected). lin = ΔL(ρ/2)/ΔL(ρ), 0.25 if second order holds.
"""
import glob
import json
import math
import sys

import numpy as np
from scipy.special import erf

NU = 0.0706
SIG = 4e-4


def phi(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    sm = z < 1e-3
    out[sm] = 1 - 3 * z[sm] / 5 + 3 * z[sm] ** 2 / 14
    zl = z[~sm]
    out[~sm] = 3 * (math.sqrt(math.pi) * erf(np.sqrt(zl)) / (4 * zl ** 1.5) - np.exp(-zl) / (2 * zl))
    return out


def diag_loss(th, tau, cT, S, c1):
    y = 1 / (tau + th)
    y = y / math.sqrt(NU * (tau * y * y).sum())
    k = tau / cT
    z = 2 * y * k * S
    return ((SIG * tau / (2 * k)) * np.exp(-z) + 0.5 * k * y * y * tau * c1 * phi(z)).sum(), y


def pair_loss(yi, yj, ki, kj, ti, tj, rho, S, c1):
    """Exact continuum loss of the 2x2 subsystem, vectorized over pairs."""
    yi, yj, ki, kj, ti, tj, rho = np.broadcast_arrays(*[np.asarray(x, dtype=np.float64)
                                                        for x in (yi, yj, ki, kj, ti, tj, rho)])
    k12 = rho * np.sqrt(ki * kj)
    a = 2 * S * yi * ki
    c = 2 * S * yj * kj
    b = 2 * S * np.sqrt(yi * yj) * k12
    t = 0.5 * np.arctan2(2 * b, a - c)
    co, si = np.cos(t), np.sin(t)
    lam = np.stack([a * co ** 2 + 2 * b * co * si + c * si ** 2, a * si ** 2 - 2 * b * co * si + c * co ** 2])
    Q = np.stack([np.stack([co, -si]), np.stack([si, co])])               # Q[l, k, P]: component l of mode k
    kd = ki * kj - k12 ** 2
    inv = np.stack([np.stack([kj, -k12]), np.stack([-k12, ki])]) / kd     # κ⁻¹ (l, m, P)
    ys, ts = np.stack([yi, yj]), np.stack([ti, tj])
    A = np.einsum("lkp,lp,lmp->kmp", Q, ys ** -0.5, inv)                   # mode k of Y^-½ κ⁻¹ e_m
    Em2 = (A ** 2 * (SIG * ts)[None]).sum(1)
    nut = np.einsum("lkp,lp->kp", Q ** 2, ys * ts)
    lam = np.maximum(lam, 1e-300)
    return (0.5 * lam / (2 * S) * (Em2 * np.exp(-lam) + c1 * nut * phi(lam.ravel()).reshape(lam.shape))).sum(0)


def side_analysis(rec):
    tau = np.asarray(rec["tau"], float)
    tpos = np.maximum(tau, tau[tau > 0].min())
    nB = len(rec["band"])
    J = np.asarray(rec["pick"], int)
    m = len(J)
    H = np.asarray(rec["H_block"], float)
    Hc = np.asarray(rec["H_ctx"], float) if "H_ctx" in rec else np.stack([np.asarray(rec["H_block"])] * 2)
    h1, h2 = Hc[0::2].mean(0), Hc[1::2].mean(0)
    off = ~np.eye(m, dtype=bool)
    dg = np.diag(H)
    rho = H / np.sqrt(np.outer(dg, dg))
    o = {"d": len(tau), "nB": nB, "m": m}
    o["frob_blk"] = float(np.sqrt((H[off] ** 2).sum() / (dg ** 2).sum()))
    xc = (h1[off] * h2[off]).sum() / (np.diag(h1) * np.diag(h2)).sum()
    raw = (H[off] ** 2).sum() / (dg ** 2).sum()
    o["xc_share"] = float(max(xc, 0) / raw)
    o["frob_blk_xc"] = float(math.sqrt(max(xc, 0)))
    f = math.sqrt((nB - 1) / (m - 1))
    o["frob_band"], o["frob_band_xc"] = o["frob_blk"] * f, o["frob_blk_xc"] * f
    o["rowmass_B"] = float(np.mean((rho ** 2 * off).sum(1)) * (nB - 1) / (m - 1))
    o["rowmass_B_xc"] = o["rowmass_B"] * o["xc_share"]
    o["maxrho"] = float(np.abs(rho[off]).max())
    o["lmin"] = float(np.linalg.eigvalsh(rho).min())
    o["split_half_corr"] = rec.get("split_half_corr_off", float("nan"))
    o["nla_over_cd"] = float(H[0, 0] / rec["gn_cd_00"])
    o["kappa_cT_over_tau"] = float(np.median(dg / np.asarray(rec["dnorm2"])[J] * rec["c_T"] / tau[J]))

    cT, S, thf = rec["c_T"], rec["S"], rec["theta_fam"]
    c1 = 2 * SIG * S ** 2 / rec["Z"]
    if thf <= 0:
        return o
    iu = np.triu_indices(m, 1)
    I, Jj = J[iu[0]], J[iu[1]]
    F = nB * (nB - 1) / (m * (m - 1))

    def dL(th, r_):
        _, y = diag_loss(th, tpos, cT, S, c1)
        k = tpos / cT
        Lc = pair_loss(y[I], y[Jj], k[I], k[Jj], tpos[I], tpos[Jj], r_, S, c1)
        L0 = pair_loss(y[I], y[Jj], k[I], k[Jj], tpos[I], tpos[Jj], 0 * r_, S, c1)
        return F * (Lc - L0).sum()

    grid = thf * np.exp(np.linspace(-math.log(10), math.log(10), 81))
    Ld = np.array([diag_loss(t, tpos, cT, S, c1)[0] for t in grid])

    def argmin(arr):
        k = int(arr.argmin())
        if 0 < k < len(grid) - 1:
            cf = np.polyfit(np.log(grid[k - 1:k + 2]), arr[k - 1:k + 2], 2)
            return (math.exp(-cf[1] / (2 * cf[0])) if cf[0] > 0 else grid[k]), False
        return grid[k], True
    thd, _ = argmin(Ld)
    o["theta_diag_over_fam"] = thd / thf
    r_raw = np.clip(rho[iu], -0.99, 0.99)
    for tag, r_ in (("raw", r_raw), ("xc", r_raw * math.sqrt(o["xc_share"]))):
        dLg = np.array([dL(t, r_) for t in grid])
        thh, edge = argmin(Ld + dLg)
        o[f"theta_ratio_{tag}"] = thh / thd
        o[f"edge_{tag}"] = edge
        d0 = dL(thf, r_)
        o[f"dL_rel_{tag}"] = float(d0 / diag_loss(thf, tpos, cT, S, c1)[0])
        o[f"lin_{tag}"] = float(dL(thf, 0.5 * r_) / d0) if d0 != 0 else float("nan")
    return o


def q(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)])
    return f"{np.median(x):.3g} [{np.quantile(x, .1):.3g}, {np.quantile(x, .9):.3g}]" if len(x) else "n/a"


def main(paths):
    import torch
    res = []
    for p in paths:
        o = torch.load(p, weights_only=False)
        for key, rec in o["sides"].items():
            a = side_analysis(rec)
            a.update({"side": key, "module": rec["module"], "layer": rec["layer"], "AB": rec["side"]})
            res.append(a)
            print(f"L{rec['layer']:<2d} {rec['module']:9s} {rec['side']} d={a['d']:5d} |B|={a['nB']:5d} m={a['m']} "
                  f"frob_blk {a['frob_blk']:.4f} (xc {a['frob_blk_xc']:.4f}, share {a['xc_share']:.2f}, split-half r "
                  f"{a['split_half_corr']:.2f}) frob_band {a['frob_band']:.3f} (xc {a['frob_band_xc']:.3f}) rowmass_B "
                  f"{a['rowmass_B']:.3f} (xc {a['rowmass_B_xc']:.3f}) max|ρ| {a['maxrho']:.3f} λmin {a['lmin']:.3f} "
                  f"nla/cd {a['nla_over_cd']:.3f} κc_T/τ {a['kappa_cT_over_tau']:.3f} | θ_diag/θ_fam "
                  f"{a.get('theta_diag_over_fam', np.nan):.3f} θ_H/θ_diag raw {a.get('theta_ratio_raw', np.nan):.3f} "
                  f"xc {a.get('theta_ratio_xc', np.nan):.3f} ΔL/L raw {a.get('dL_rel_raw', np.nan):+.2e} lin "
                  f"{a.get('lin_raw', np.nan):.3f}", flush=True)
    print("\nmedian [q10, q90] over sides:")
    keys = ["frob_blk", "frob_blk_xc", "xc_share", "frob_band", "frob_band_xc", "rowmass_B", "rowmass_B_xc", "maxrho",
            "lmin", "nla_over_cd", "kappa_cT_over_tau", "theta_ratio_raw", "theta_ratio_xc", "dL_rel_raw"]
    for mname in sorted({r["module"] for r in res}) + ["ALL"]:
        rs = [r for r in res if mname == "ALL" or r["module"] == mname]
        print(f"  {mname} (n={len(rs)}): " + "; ".join(f"{k} {q([r.get(k) for r in rs])}" for k in keys))
    json.dump(res, open(paths[0].rsplit("/", 1)[0] + "/summary.json", "w"), indent=1, default=float)
    print("L6_ANALYZE_OK")


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(glob.glob("/mnt/home/nghosh/lora/results/link_L6/s4500_*.pt")))
