"""L*_T of docs/notes/polar_step_flow.md Section 5b (Proposition 7, c-free form) from the w̄ share sums.
Per side and metric Y = S Sᵀ (S = D^-1/2 N^-1/2 for the N family; S = I; S = diag(Dc)^-1/2), Y from the step-400 state:
  S² = PSD part of sym(Ḡ1 Y Ḡ2ᵀ) (split-half), τ = ν tr(Y C_d), A = (S² + τ C_r)^-1/2  (C_r ⊗ C_d = the absolute B16
  gradient-noise covariance: bias-corrected, C_d = Cd_raw / tr Cr_raw, so tr(C_r) C_d = E ξᵀξ).
  Modes: A^1/2 C_r A^1/2 = U_r diag(a) U_rᵀ and Sᵀ C_d S = V diag(b) Vᵀ (same eigenvalues as Y^1/2 C_d Y^1/2, and
  Y^1/2 V_d = S V), κ_ab = a_a b_b. Γ_k = U_rᵀ A^1/2 Ḡ_k S V, γ² = Γ_1 ∘ Γ_2 (split-half product).
  Λ(e) = -Σ γ²/(2κ) ω + (e/4) Σ κ ω, ω = 1 - exp(-2 e κ T), e = ε/c; minimised over e on a log grid, then refined.
  Stability: with H = C/c the modes of P^1/2 H P^1/2 are λ = κ/c and ε = e c, so ε λ_max = e κ_max (c cancels).
  Saturation: share of Σγ² (signed, and of Σ|γ²|) on modes with 2 e* κ T > 1.
Variants: full (Ḡ1 = shares {1,2}, Ḡ2 = {3,4}, noise from all four); h1 (shares 1 vs 2, noise from 1+2); h2 (3 vs 4).
usage: python lstar.py <w̄ share dirs (4, comma)> <ckpt> <out json>"""
import json
import math
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: jfun.py's helpers
from jfun import NU, DELTA, ORDER, dev, moments  # noqa: E402
from jfun_bar import load  # noqa: E402

from lora_playground.checkpoint import read_checkpoint  # noqa: E402

TS = (200, 600, 5000)


def sym_pow(M, p):
    e, V = torch.linalg.eigh(0.5 * (M + M.T))
    return (V * e.clamp_min(e.max() * 1e-14).pow(p)) @ V.T


def S_of(st, s, kind, d):
    if kind == "I":
        return torch.eye(d, dtype=torch.float64, device=dev)
    q = st["Q" if s == "A" else "P"].to(dev, torch.float64)
    Dc = (q + DELTA * q.max()) / q.max()
    if kind == "qinv":
        return torch.diag(Dc.rsqrt())
    U = torch.linalg.qr(st[f"lroiU_{s}"].to(dev, torch.float64))[0]
    K, l = st[f"lroiK_{s}"].to(dev, torch.float64), st[f"lroil_{s}"].to(dev, torch.float64)
    Nis = (torch.eye(d, dtype=torch.float64, device=dev) - U @ U.T) * l.rsqrt() + (U * K.rsqrt()) @ U.T
    D = st[f"lroiD_{s}"].to(dev, torch.float64) if kind == "phi" else Dc
    return D.rsqrt()[:, None] * Nis


def Lam(e, g2, kap, T):
    om = -torch.expm1(-2 * e * kap * T)
    return (-(g2 / (2 * kap) * om).sum() + e / 4 * (kap * om).sum()).item()


def minimise(g2, kap, T):
    kmax = kap.max().item()
    e0 = 1.0 / (2 * kmax * T)
    grid = [e0 * 10 ** (x / 10) for x in range(-60, 61)]            # 1e-6 .. 1e6 x e0
    vals = [Lam(e, g2, kap, T) for e in grid]
    i = min(range(len(vals)), key=vals.__getitem__)
    lo, hi = math.log(grid[max(i - 1, 0)]), math.log(grid[min(i + 1, len(grid) - 1)])
    for _ in range(40):                                              # golden section in log e
        m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if Lam(math.exp(m1), g2, kap, T) < Lam(math.exp(m2), g2, kap, T):
            hi = m2
        else:
            lo = m1
    e = math.exp(0.5 * (lo + hi))
    sat = (2 * e * kap * T > 1)
    return {"L": Lam(e, g2, kap, T), "e": e, "e_kmax_T": e * kmax * T, "eps_lam_max": e * kmax,
            "edge_grid": i in (0, len(grid) - 1), "flag_unstable": e * kmax > 0.1,
            "sat_frac_signed": (g2[sat].sum() / g2.sum()).item(),
            "sat_frac_abs": (g2[sat].abs().sum() / g2.abs().sum()).item()}


def variant(Pa, Pb, Pn, Sm, r):
    g2, kap, out = modes(Pa, Pb, Pn, Sm, r)
    for T in TS:
        out[f"T{T}"] = minimise(g2, kap, T)
    return out


def modes(Pa, Pb, Pn, Sm, r):
    """(γ², κ, diagnostics) of Proposition 7's modes for metric Y = Sm Smᵀ (split-half γ², c-free κ)."""
    G1, G2 = moments(Pa, r)[0], moments(Pb, r)[0]
    _, Cr, Cd, _ = moments(Pn, r)
    Y = Sm @ Sm.T
    S2 = 0.5 * (G1 @ Y @ G2.T + G2 @ Y @ G1.T)
    e, V = torch.linalg.eigh(S2)
    S2p = (V * e.clamp_min(0)) @ V.T
    Bd = Sm.T @ Cd @ Sm
    b, Vd = torch.linalg.eigh(0.5 * (Bd + Bd.T))
    tau = NU * b.sum()
    Ah = sym_pow(S2p + tau * Cr, -0.25)                             # A^1/2
    a, Ur = torch.linalg.eigh(Ah @ Cr @ Ah)
    kap = a.clamp_min(0)[:, None] * b.clamp_min(0)[None, :]
    G1p = Ur.T @ Ah @ G1 @ Sm @ Vd; G2p = Ur.T @ Ah @ G2 @ Sm @ Vd
    g2 = G1p * G2p
    keep = kap > kap.max() * 1e-14
    g2, kap = g2[keep], kap[keep]
    out = {"neg_mass_gamma2": (-g2[g2 < 0].sum() / g2.abs().sum()).item(), "kappa_max": kap.max().item()}
    return g2, kap, out


def main():
    db, ckpt, outp = sys.argv[1].split(","), sys.argv[2], sys.argv[3]
    ps_all = read_checkpoint(ckpt)["payload"]["pair_state"]
    stems = sorted(s[:-3] for s in os.listdir(db[0]) if s.startswith("L"))
    stems.sort(key=lambda t: ("down_proj" in t or "up_proj" in t, t))
    res = []
    for stem in stems:
        P, (name, side, r) = load(db, stem)
        d = P[0]["sG"].shape[1]
        L = int(re.search(r"layers\.(\d+)", name).group(1)); st = ps_all[7 * L + ORDER.index(name.split(".")[-1])]
        row = {"name": name, "side": side, "d": d, "metrics": {}}
        for kind in ("phi", "cand", "I", "qinv"):
            Sm = S_of(st, side, kind, d)
            row["metrics"][kind] = {"full": variant(P[:2], P[2:], P, Sm, r), "h1": variant(P[:1], P[1:2], P[:2], Sm, r),
                                    "h2": variant(P[2:3], P[3:], P[2:], Sm, r)}
            del Sm
            torch.cuda.empty_cache()
        res.append(row)
        M = row["metrics"]
        print(f"== {stem} L*600 phi {M['phi']['full']['T600']['L']:.4g} cand {M['cand']['full']['T600']['L']:.4g} "
              f"I {M['I']['full']['T600']['L']:.4g} qinv {M['qinv']['full']['T600']['L']:.4g} | eps*lam phi "
              f"{M['phi']['full']['T600']['eps_lam_max']:.3g} I {M['I']['full']['T600']['eps_lam_max']:.3g} | sat phi "
              f"{M['phi']['full']['T600']['sat_frac_signed']:.2f} I {M['I']['full']['T600']['sat_frac_signed']:.2f} | "
              f"g2neg {M['phi']['full']['neg_mass_gamma2']:.3f}", flush=True)
        json.dump(res, open(outp, "w"), indent=1)
    print("LSTAR_OK", len(res))


if __name__ == "__main__":
    main()
