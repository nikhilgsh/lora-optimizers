"""Coordinator add-on to the U2 gate: Quad and QuadM (definitions from results/gamma_stress/offline/check3_shrink.py,
commit 4b574639, other worktree), on the matched B128 T, plus the θ-argmin of every cheap criterion for the dense
family P = (T_1 + θ I)⁻¹.

Per side (inputs as estimator_fa.py; T_h = B128 second moment of half h, x̄_h = m_h / n the half's mean gradient rows):
  Quad (P)  = tr(P T_2)² / tr(P T_2 P T_2)        quadratic-model optimal-η decrease, curvature ∝ gradient second
                                                   moment ∝ signal ∝ T (check3 "quad", plug-in; its Wishart bias
                                                   correction is monotone in this ratio at fixed n, so it cannot
                                                   change an arm order or an argmax)
  QuadM(P)  = tr(P M_c)² / tr(P T_2 P T_2),  M_c = sym(x̄_1ᵀ x̄_2)   (signal shape measured: cross-half outer product
                                                   of the mean gradient rows; unbiased for E[x̄]ᵀE[x̄]. NOTE x̄_1 comes
                                                   from the half that also builds P.)
  QuadM2(P) = tr(P M̂_2)² / tr(P T_2 P T_2),  M̂_2 the within-half-2 U-statistic of the mean outer product
                                                   (independent of P; estimator_fa's Q with curvature T_2 in place of T16_2)
  Higher is better for all three; each is reported divided by its P = I value.
θ-argmin over θ/τ̄_1 ∈ logspace(−6, 3, 181) (+ bounded refinement), for P = (T_1 + θI)⁻¹ in T_1's eigenbasis
(λ, V): Quad, QuadM, QuadM2, and KLf, KLr, J (definitions in estimator_fa.py) at θ_ref = 0.1125 τ̄_2.
usage: python quad_theta.py <side.pt> <polon_state.pt> <out.json>
"""
import json
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import torch
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package (results/ dir)
from estimator_fa import C_ARMS, f64, polon_stored_C, t_at_batch  # noqa: E402

GRID = np.logspace(-6, 3, 181)
C_REF = 0.1125


def main(side_path, state_path, out_path):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    z = torch.load(side_path, map_location="cpu", weights_only=False)
    n = z["n"]
    S0, S1 = z["S0"].to(f64), z["S1"].to(f64)
    m0, m1 = z["m0"].to(f64), z["m1"].to(f64)
    T1, _ = t_at_batch(S0, m0, n)
    T2, M2 = t_at_batch(S1, m1, n)
    Mc = (m0 / n).T @ (m1 / n)
    Mc = 0.5 * (Mc + Mc.T)
    d = T1.shape[0]
    tb1, tb2 = T1.trace().item() / d, T2.trace().item() / d
    Sig = T2 + C_REF * tb2 * torch.eye(d, dtype=f64)
    Sinv = torch.cholesky_inverse(torch.linalg.cholesky(Sig))
    ldS = torch.linalg.slogdet(Sig)[1].item()
    lam, V = torch.linalg.eigh(T1)
    lam = lam.clamp_min(0)
    H = V.T @ T2 @ V
    h, H2 = H.diagonal().clone(), H * H
    mc, m2 = (V.T @ Mc @ V).diagonal().clone(), (V.T @ M2 @ V).diagonal().clone()
    si = (V.T @ Sinv @ V).diagonal().clone()
    del H

    # P = I references
    ref = {"Quad": T2.trace().item() ** 2 / (T2 * T2).sum().item(),
           "QuadM": Mc.trace().item() ** 2 / (T2 * T2).sum().item(),
           "QuadM2": M2.trace().item() ** 2 / (T2 * T2).sum().item()}

    def quads_P(P):
        PT = P @ T2
        den = (PT * PT.T).sum().item()
        return {"Quad": -((P * T2).sum().item() ** 2 / den) / ref["Quad"],
                "QuadM": -((P * Mc).sum().item() ** 2 / den) / ref["QuadM"],
                "QuadM2": -((P * M2).sum().item() ** 2 / den) / ref["QuadM2"]}

    arms = {}
    for c in C_ARMS:
        arms[f"dense_{c}"] = quads_P((V / (lam + c * tb1)) @ V.T)
    arms["pow½_0.45"] = quads_P((V * (lam + 0.45 * tb1).rsqrt()) @ V.T)
    Z = torch.load(state_path, map_location="cpu", weights_only=False)
    name = os.path.basename(side_path)[:-3]
    s = name[-1]
    pair = [i for i, nm in Z["names"].items() if nm == name[:-2]][0]
    P, _ = polon_stored_C(Z["pair_state"][pair], s, d, Z["delta"])
    arms["polon_stored"] = quads_P(P)

    def crit(name_, g):
        th = g * tb1
        w = 1.0 / (lam + th)
        den = (w @ (H2 @ w)).item()
        if name_ == "Quad":
            return -((w * h).sum().item() ** 2 / den) / ref["Quad"]
        if name_ == "QuadM":
            return -((w * mc).sum().item() ** 2 / den) / ref["QuadM"]
        if name_ == "QuadM2":
            return -((w * m2).sum().item() ** 2 / den) / ref["QuadM2"]
        me = ((w * (h + C_REF * tb2)).sum().item()) / d
        mie = (((lam + th) * si).sum().item()) / d
        mle = (-(lam + th).log().sum().item() + ldS) / d
        if name_ == "KLf":
            return math.log(me) - mle
        if name_ == "KLr":
            return math.log(mie) + mle
        return math.sqrt(me * mie) - 1.0

    argmin = {}
    for c in ("Quad", "QuadM", "QuadM2", "KLf", "KLr", "J"):
        v = np.array([crit(c, g) for g in GRID])
        i = int(np.argmin(v))
        best = float(GRID[i])
        if 0 < i < len(GRID) - 1:
            r = minimize_scalar(lambda lg: crit(c, 10 ** lg), bounds=(np.log10(GRID[i - 1]), np.log10(GRID[i + 1])),
                                method="bounded", options={"xatol": 1e-3})
            best = float(10 ** r.x)
        argmin[c] = {"c": best, "edge": bool(i in (0, len(GRID) - 1)), "val": float(v[i])}
    json.dump({"side": name, "d": d, "n": n, "tb1": tb1, "arms": arms, "argmin": argmin}, open(out_path, "w"), indent=1)
    print("QUAD_OK", name, {k: round(v["c"], 4) for k, v in argmin.items()})


if __name__ == "__main__":
    main(*sys.argv[1:4])
