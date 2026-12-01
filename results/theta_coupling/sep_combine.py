"""Assemble sep.py's G columns and read out tr f(M̃) (joint) against Σ_s tr f(M̃_ss) (pinched), f ∝ z² φ(z).

M̃(θ) = P̃(θ)^{1/2} H_K P̃(θ)^{1/2} on the selected basis (sep.py docstring), z its eigenvalues (z = 2μS).
Reported at θ = θ₀ on every side, split by z < Z_SPLIT and z ≥ Z_SPLIT (the joint split uses the joint eigenvalues,
the pinched split the per-side eigenvalues), and a scan of θ on side 0 with the others at θ₀.
usage: python sep_combine.py <prefix> [n_slice]
"""
import json
import math
import sys

import numpy as np

Z_SPLIT = 1.21
T_RUN = 9000
pre = sys.argv[1]
n_slice = int(sys.argv[2]) if len(sys.argv) > 2 else 4
sl = [np.load(f"{pre}_slice{q}.npz") for q in range(n_slice)]
d0 = sl[0]
K = len(d0["side"])
H = np.full((K, K), np.nan)
for d in sl:
    for c, k in enumerate(d["mine"]):
        H[:, k] = d["cols"][:, c]
have = ~np.isnan(H).any(0)
print(f"columns present {have.sum()}/{K}")
side, rho, t = d0["side"], d0["rho_sel"], d0["t_sel"]
ns = len(d0["s_side"])
names = [str(x) for x in d0["side_names"]]
eta = float(d0["eta"])


def phi(z):
    z = np.asarray(z, float)
    out = np.empty_like(z)
    small = z < 1e-3
    out[small] = 1 - 0.6 * z[small]
    zz = z[~small]
    erf = np.vectorize(math.erf, otypes=[float])
    out[~small] = 0.75 * math.sqrt(math.pi) * zz ** -1.5 * erf(np.sqrt(zz)) - 1.5 / zz * np.exp(-zz)
    return out


f = lambda z: z * z * phi(np.maximum(z, 0))


def ptil(theta):
    nW = np.array([math.sqrt(float((d0[f"w_{q}"] / (d0[f"t_{q}"] + theta[q]) ** 2).sum()))
                   for q in range(ns)])
    return (T_RUN / eta) * (d0["s_side"][side] / nW[side]) * rho / (t + theta[side])


def readout(theta, idx):
    """(F_joint, F_pinched, split dicts, joint z, pinched z) on the basis subset idx."""
    p = ptil(theta)[idx]
    Hs = H[np.ix_(idx, idx)]
    Hs = 0.5 * (Hs + Hs.T)
    sq = np.sqrt(p)
    zj = np.linalg.eigvalsh(sq[:, None] * Hs * sq[None, :])
    zp = []
    for q in range(ns):
        m = side[idx] == q
        if m.any():
            zp.append(np.linalg.eigvalsh(sq[m][:, None] * Hs[np.ix_(m, m)] * sq[m][None, :]))
    zp = np.concatenate(zp)
    sp = lambda z: {"lo": float(f(z[z < Z_SPLIT]).sum()), "hi": float(f(z[z >= Z_SPLIT]).sum())}
    return float(f(zj).sum()), float(f(zp).sum()), sp(zj), sp(zp), zj, zp


idx = np.where(have)[0]
Hh = H[np.ix_(idx, idx)]
asym = np.linalg.norm(Hh - Hh.T) / np.linalg.norm(Hh)
th0 = d0["th0"].astype(float)
Fj, Fp, sj, spn, zj, zp = readout(th0, idx)
out = {"n_dirs": int(len(idx)), "asym_rel": float(asym), "F_joint": Fj, "F_pinched": Fp, "ratio": Fj / Fp,
       "joint_split": sj, "pinched_split": spn,
       "ratio_lo": sj["lo"] / spn["lo"] if spn["lo"] else float("nan"),
       "ratio_hi": sj["hi"] / spn["hi"] if spn["hi"] else float("nan"),
       "z_joint_range": [float(zj.min()), float(zj.max())], "z_pinched_range": [float(zp.min()), float(zp.max())],
       "n_joint_hi": int((zj >= Z_SPLIT).sum()), "n_pinched_hi": int((zp >= Z_SPLIT).sum()), "sides": names}
# diagonal-only (per-direction) reference and per-pair pinching (A with B of the same pair)
p = ptil(th0)[idx]
zd = p * np.diag(Hh)
out["F_diag_only"] = float(f(zd).sum())
print(f"directions {len(idx)}; ‖H-Hᵀ‖/‖H‖ {asym:.2e}")
print(f"tr f(M) joint {Fj:.4e} | pinched Σ_s tr f(M_ss) {Fp:.4e} | ratio {Fj / Fp:.3f}")
print(f"  z < {Z_SPLIT}: joint {sj['lo']:.4e} pinched {spn['lo']:.4e} ratio {out['ratio_lo']:.3f}")
print(f"  z ≥ {Z_SPLIT}: joint {sj['hi']:.4e} pinched {spn['hi']:.4e} ratio {out['ratio_hi']:.3f} "
      f"(#eig ≥ {Z_SPLIT}: joint {out['n_joint_hi']}, pinched {out['n_pinched_hi']})")
print(f"  z range joint [{zj.min():.3g}, {zj.max():.3g}], pinched [{zp.min():.3g}, {zp.max():.3g}]; "
      f"diagonal-only Σ f(p̃ H_ii) {out['F_diag_only']:.4e}")
for q in range(ns):
    m = side[idx] == q
    zq = np.linalg.eigvalsh(np.sqrt(p[m])[:, None] * Hh[np.ix_(m, m)] * np.sqrt(p[m])[None, :])
    print(f"  side {names[q]}: {m.sum()} dirs, own-block z in [{zq.min():.3g}, {zq.max():.3g}], tr f {f(zq).sum():.4e}")

# θ scan on side 0, others at θ₀
scan = []
grid = th0[0] * np.r_[0.0, np.logspace(-3, 2, 41)]
for th in grid:
    th_ = th0.copy()
    th_[0] = th
    Fj_, Fp_, _, _, _, _ = readout(th_, idx)
    scan.append((float(th), Fj_, Fp_))
scan = np.array(scan)
lg = np.log(scan[1:, 0])
dj = np.gradient(scan[1:, 1], lg)
dp = np.gradient(scan[1:, 2], lg)
out["scan_side"] = names[0]
out["scan"] = {"theta": scan[:, 0].tolist(), "F_joint": scan[:, 1].tolist(), "F_pinched": scan[:, 2].tolist(),
               "dFj_dlntheta": dj.tolist(), "dFp_dlntheta": dp.tolist()}
print(f"θ scan on {names[0]} (θ₀ = {th0[0]:.3e}), others at θ₀: θ/θ₀, F_joint, F_pinched, dF_j/dlnθ ÷ dF_p/dlnθ")
for k in range(0, len(scan) - 1, 5):
    th, a_, b_ = scan[k + 1]
    print(f"  {th / th0[0]:9.3g}  {a_:.4e}  {b_:.4e}  {dj[k] / dp[k] if dp[k] else float('nan'):.3f}")
json.dump(out, open(pre + "_combined.json", "w"), indent=1)
