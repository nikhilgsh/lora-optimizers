"""Discriminating check of the per-side noise surrogate: final-step noise loss of the damped-inverse family on each
side, L_side(θ) = χ_p (c_T / (6 T)) Σ_j z_j² φ(z_j), z_j = ζ w_j, ζ = K/√Σ τ/(τ+θ)², K = 2 χ_d S/(c_T √ν),
S = s_p T/(2η) (theta_derivation.md Prop. 4, same inputs as link_L2/fam_pers.py: rot_cache spectra, s4500 cand).
Summed over sides at θ → 0 (undamped inverse), θ = τ_median, θ → ∞ (identity). The whole-network cross-fit SLQ
(m_spectrum/README.md) gives identity / polon = 1.55e-1 / 6.29e-2 = 2.46. A surrogate that ranks identity at or
below the inverse contradicts it.
# SPLIT: n/a, cached spectra only; selects nothing
"""
import math, sys
import numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")      # bootstrap: NM's phi/NU, not a package
import nm  # noqa: E402
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
NTOK, T = 23456, 9000
st = sys.argv[1] if len(sys.argv) > 1 else "s4500_cand"
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith(st + "|")})
print(f"{st}: {len(sides)} sides")
for chi_p, chi_d in ((1.0, 1.0), (56.0, 1.0), (56.0, 56.0)):
    tot = {"inv": 0.0, "mid": 0.0, "id": 0.0}
    for sd in sides:
        tau = C[sd + "|tau"]; tau = tau[tau > 0].astype(np.float64)
        nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]
        cT = r / NTOK
        K = 2 * chi_d * (s_p * T / (2 * eta)) / (cT * math.sqrt(nm.NU))
        for name, th in (("inv", tau.min() * 1e-8), ("mid", float(np.median(tau))), ("id", tau.max() * 1e8)):
            w = tau / (tau + th); zeta = K / math.sqrt(float((tau / (tau + th) ** 2).sum()))
            z = zeta * w
            tot[name] += chi_p * cT / (6 * T) * float((z ** 2 * nm.phi(z)).sum())
    print(f"  price χ_p={chi_p:g} drain χ_d={chi_d:g}: noise nats inverse {tot['inv']:.3e}  θ=median τ {tot['mid']:.3e}  "
          f"identity {tot['id']:.3e}  identity/inverse {tot['id'] / tot['inv']:.2f}")
