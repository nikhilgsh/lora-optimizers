"""Whitened-relative-error damping rule (coordinator's FOAM-style test): θ_τ = the smallest θ with h(θ) ≤ τ.

Per side, T_1, T_2 = B128 second moments of the two halves of the n = 512 capture (estimator_fa.t_at_batch).
  h_F(θ) = ‖C^-½ (T_2 + θI − C) C^-½‖_F / √d,   h_2(θ) = the same with the spectral norm,
C = T̂ + θI the estimator's damped model: dense C = T_1 + θI; structured C fitted to T_1 + θI at damping θ (so T̂
depends on θ; h is evaluated self-consistently):
  emu   polon refresh emulation (cold random basis, 3 refreshes, KL selection), C = Ψ^½(I + U(K−I)Uᵀ)Ψ^½, Ψ = diag(T_1)+θ
  fa20  warm one-step-per-refresh FA, 20 refreshes, floor θ, C = diag(Ψ) + Ψ_prev^½ U (K−I) Uᵀ Ψ_prev^½
  (as estep_ksweep.py), k ∈ {64, 128, 256, 512, 1024}, k ≤ d/2. ‖C^-½ X C^-½‖ = ‖L⁻¹ X L⁻ᵀ‖ (L = chol C) for both norms.
Phase "dense": h_F, h_2 of the dense estimator on c = θ/τ̄_1 ∈ logspace(−3, 1.5, 91) -> rows. τ is calibrated from
these rows (foam_summary.py: τ = median over sides of h(0.1), which makes the median θ_τ/τ̄ = 0.1 when each h is
decreasing). Phase "struct": for given τ_F, τ_2, bisection in log c on [1e-3, 30] (14 steps) per (estimator, k, norm);
non-PD C counts as h = ∞. Edge flags when h(1e-3) ≤ τ or h(30) > τ.
usage: python foam_theta.py dense  <side.pt> <out.json>
       python foam_theta.py struct <side.pt> <out.json> <tau_F> <tau_2>
"""
import json
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package (results/ dir)
from estimator_fa import f64, polon_refresh, t_at_batch, warm_basis  # noqa: E402

KS = (64, 128, 256, 512, 1024)


def spec_norm(M, iters=60):
    """Largest |eigenvalue| of symmetric M by power iteration (deterministic start), lower bound refined by Rayleigh."""
    v = torch.ones(M.shape[0], dtype=f64) / math.sqrt(M.shape[0])
    v = v + 0.01 * torch.linspace(-1, 1, M.shape[0], dtype=f64)
    lam = 0.0
    for _ in range(iters):
        w = M @ v
        lam = w.norm().item()
        v = w / max(lam, 1e-300)
    return lam


def h_of(C, X):
    """(h_F, h_2) of L⁻¹ X L⁻ᵀ, L = chol(C); (inf, inf) if C is not PD."""
    L, info = torch.linalg.cholesky_ex(0.5 * (C + C.T))
    if int(info) != 0:
        return math.inf, math.inf
    Y = torch.linalg.solve_triangular(L, X, upper=False)
    Y = torch.linalg.solve_triangular(L, Y.T, upper=False)
    Y = 0.5 * (Y + Y.T)
    return Y.norm().item() / math.sqrt(X.shape[0]), spec_norm(Y)


def load(side_path):
    z = torch.load(side_path, map_location="cpu", weights_only=False)
    n = z["n"]
    T1, _ = t_at_batch(z["S0"].to(f64), z["m0"].to(f64), n)
    T2, _ = t_at_batch(z["S1"].to(f64), z["m1"].to(f64), n)
    return T1, T2


def dense(side_path, out_path):
    T1, T2 = load(side_path)
    d = T1.shape[0]
    tb = T1.trace().item() / d
    lam, V = torch.linalg.eigh(T1)
    lam = lam.clamp_min(0)
    H = V.T @ (T2 - T1) @ V
    cs = np.logspace(-3, 1.5, 91)
    hF, h2 = [], []
    for c in cs:
        w = (lam + c * tb).rsqrt()
        Y = w[:, None] * H * w[None, :]
        hF.append(Y.norm().item() / math.sqrt(d))
        h2.append(spec_norm(Y))
    ev = lam.flip(0)
    out = {"side": os.path.basename(side_path)[:-3], "d": d, "tbar": tb, "c": cs.tolist(), "hF": hF, "h2": h2,
           "eff_rank": (ev.sum() ** 2 / (ev ** 2).sum()).item() / d}
    json.dump(out, open(out_path, "w"))
    print("FOAM_DENSE_OK", out["side"])


def struct(side_path, out_path, tauF, tau2):
    T1, T2 = load(side_path)
    d = T1.shape[0]
    tb = T1.trace().item() / d
    I = torch.eye(d, dtype=f64)
    dT = T1.diagonal().clone()

    def models(k, c):
        th = c * tb
        Sig = T1 + th * I
        Psi = dT + th
        sq = Psi.sqrt()
        U0 = torch.linalg.qr(torch.randn(d, k, generator=torch.Generator().manual_seed(7), dtype=f64))[0]
        U, K, _ = polon_refresh(Sig / (sq[:, None] * sq[None, :]), U0, k, n_ref=3)
        C_emu = sq[:, None] * (I + (U * (K - 1)) @ U.T) * sq[None, :]
        Ub = U
        for t in range(1, 21):
            sq = Psi.sqrt()
            U, K, _ = polon_refresh(Sig / (sq[:, None] * sq[None, :]), Ub, k, seed=t)
            W = sq[:, None] * U
            Psi_new = (dT + th - (W * W * (K - 1)).sum(1)).clamp_min(th)
            Ub = warm_basis(U, Psi, Psi_new)
            Psi = Psi_new
        C_fa = torch.diag(Psi) + (W * (K - 1)) @ W.T
        X = T2 + th * I
        return {"emu": h_of(C_emu, X - C_emu), "fa20": h_of(C_fa, X - C_fa)}

    out = {"side": os.path.basename(side_path)[:-3], "d": d, "tauF": tauF, "tau2": tau2, "rows": []}
    for k in [k for k in KS if k <= d // 2]:
        cache = {}

        def H(c):
            if c not in cache:
                cache[c] = models(k, c)
            return cache[c]
        lo, hi = math.log(1e-3), math.log(30.0)
        for est in ("emu", "fa20"):
            for ni, tau in ((0, tauF), (1, tau2)):
                f = lambda lc: H(math.exp(lc))[est][ni]
                a, b = lo, hi
                edge = None
                if f(a) <= tau:
                    edge, b = "low", a
                elif f(b) > tau:
                    edge, a = "high", b
                else:
                    for _ in range(14):
                        m = 0.5 * (a + b)
                        if f(m) <= tau:
                            b = m
                        else:
                            a = m
                out["rows"].append({"est": est, "k": k, "norm": "F" if ni == 0 else "2", "c": math.exp(b),
                                    "edge": edge})
        json.dump(out, open(out_path, "w"), indent=1)
        print(f"k {k} done", flush=True)
    print("FOAM_STRUCT_OK", out["side"])


if __name__ == "__main__":
    if sys.argv[1] == "dense":
        dense(sys.argv[2], sys.argv[3])
    else:
        struct(sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]))
