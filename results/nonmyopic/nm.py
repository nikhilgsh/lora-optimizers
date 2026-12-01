"""Non-myopic per-direction gain model: noisy quadratic per direction, final loss over a linear-decay schedule.

Direction j (one eigenvector of the gradient second moment T of one LoRA side):
    loss ½ h x²,  gradient h x + ξ,  Var ξ = n per step,  step Δx = -q_t (gradient),  q_t = ε_t y  (per-step gain).
The shape y is normalized by Σ_j y_j² ν n_j = 1 (merged-Frobenius rule, step noise-dominated); ε_t carries the
schedule. Momentum: EMA-Nesterov (optim.py cw_nesterov), m_t = βm_{t-1} + (1-β)g_t, u_t = βm_t + (1-β)g_t.

Functions:
    nu(beta)                      open-loop noise factor Σ a_k² of the filter (0.0706 at β = 0.9)
    phi(z), psi(z)                decay-window functions of the continuum final loss on a linear decay
    loss_cont(y, h, n, s2, eps0, T)   continuum final loss of a fixed shape on ε_t = ε0(1 - t/T)
    closed_loop_factor(z, beta)   stationary displacement variance with momentum over the SGD-continuum value q n/(2h)
    loss_mom_exact(...)           exact expected final loss of the discrete EMA-Nesterov recursion (any schedule)
    loss_sgd_exact(...)           exact expected final loss of the discrete momentum-free recursion
    propagate(...)                piecewise-constant-gain continuum propagation of X = m² + V (real-data use)
"""
import math

import numpy as np
from scipy.special import erf


def nu(beta=0.9, n=4000):
    a = (1 - beta) * beta ** (np.arange(n) + 1.0)
    a[0] = 1 - beta ** 2
    return float((a ** 2).sum())


NU = nu(0.9)
ZC = 13.575      # linear momentum edge of the EMA-Nesterov step at β = 0.9 (window_noise.py)


def phi(z):
    """φ(z) := 3∫₀¹ x² e^{-z x²} dx, φ(0) = 1, φ ~ (3√π/4) z^{-3/2} for z ≫ 1."""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    sm = z < 1e-3
    zs = z[sm]
    out[sm] = 1 - 3 * zs / 5 + 3 * zs ** 2 / 14
    zl = z[~sm]
    out[~sm] = 3 * (math.sqrt(math.pi) * erf(np.sqrt(zl)) / (4 * zl ** 1.5) - np.exp(-zl) / (2 * zl))
    return out


def psi(z):
    """ψ(z) := φ + zφ'/2 = φ/4 + 3e^{-z}/4 (the drain factor of the marginal noise cost); ψ(0) = 1."""
    z = np.asarray(z, dtype=np.float64)
    return phi(z) / 4 + 0.75 * np.exp(-z)


def loss_cont(y, h, n, s2, eps0, T, V0=0.0):
    """Continuum final loss Σ-able per direction for a fixed shape y on ε_t = ε0(1 - t/T), no momentum correction:
        L = (s²/(2h)) e^{-z} + ½ h y² n c₁ φ(z) + ½ h V0 e^{-z},  z = y h ε0 T,  c₁ = ε0² T / 3 = Σ ε_t²."""
    z = y * h * eps0 * T
    c1 = eps0 ** 2 * T / 3
    return (s2 / (2 * h) + 0.5 * h * V0) * np.exp(-z) + 0.5 * h * y ** 2 * n * c1 * phi(z)


def _lyap_var(F, b):
    FF = np.einsum("...ij,...kl->...ikjl", F, F).reshape(F.shape[:-2] + (4, 4))
    rhs = np.einsum("...i,...j->...ij", b, b).reshape(F.shape[:-2] + (4,))
    return np.linalg.solve(np.eye(4) - FF, rhs[..., None])[..., 0].reshape(F.shape[:-2] + (2, 2))


def closed_loop_factor(z, beta=0.9):
    """f(z) = Var_closed(x) / (q n / (2h)) at per-step z = q h (stationary, unit noise). f(0) = 1; NaN past the edge.
    State (x, m_{t-1}) in gradient units w = h x: w' = (1 - z(1-β²)) w - z β² m - z (1-β²) ξ, m' = (1-β) w + β m + (1-β) ξ."""
    z = np.maximum(np.atleast_1d(np.asarray(z, dtype=np.float64)), 1e-9)
    b2 = beta * beta
    F = np.zeros(z.shape + (2, 2))
    F[..., 0, 0] = 1 - z * (1 - b2)
    F[..., 0, 1] = -z * b2
    F[..., 1, 0] = 1 - beta
    F[..., 1, 1] = beta
    b = np.zeros(z.shape + (2,))
    b[..., 0] = -z * (1 - b2)
    b[..., 1] = 1 - beta
    S = _lyap_var(F, b)
    f = S[..., 0, 0] / (z / 2)
    rho = np.max(np.abs(np.linalg.eigvals(F)), -1)
    f[rho >= 1] = np.nan
    return f


def loss_mom_exact(q, h, n, x0, V0=0.0, beta=0.9, m0_steady=False):
    """Exact expected final loss ½h(E[x_T]² + Var x_T) of the discrete EMA-Nesterov recursion.
    q: (T,) per-step gains for a shared schedule times a per-direction shape, given as q[t] * 1 with h, n, x0 arrays
    broadcast; pass q as an array of shape (T, ...) broadcastable with h. Momentum buffer starts at 0 (or at its
    steady value h x0 if m0_steady)."""
    b2 = beta * beta
    h = np.asarray(h, dtype=np.float64)
    shape = np.broadcast(h, n, x0, q[0]).shape
    mx = np.broadcast_to(np.asarray(x0, dtype=np.float64), shape).copy()
    mm = (h * mx).copy() if m0_steady else np.zeros(shape)
    Cxx = np.broadcast_to(np.asarray(V0, dtype=np.float64), shape).copy()
    Cxm = np.zeros(shape)
    Cmm = np.zeros(shape)
    for qt in q:
        a = 1 - qt * (1 - b2) * h
        bm = -qt * b2
        bx = -qt * (1 - b2)
        c_ = (1 - beta) * h
        mx, mm = a * mx + bm * mm, c_ * mx + beta * mm
        nCxx = a * a * Cxx + 2 * a * bm * Cxm + bm * bm * Cmm + bx * bx * n
        nCxm = a * c_ * Cxx + (a * beta + bm * c_) * Cxm + bm * beta * Cmm + bx * (1 - beta) * n
        nCmm = c_ * c_ * Cxx + 2 * c_ * beta * Cxm + beta * beta * Cmm + (1 - beta) ** 2 * n
        Cxx, Cxm, Cmm = nCxx, nCxm, nCmm
    return 0.5 * h * (mx ** 2 + Cxx)


def loss_sgd_exact(q, h, n, x0, V0=0.0):
    """Exact expected final loss of x' = x - q_t (h x + ξ) (no momentum); q (T, ...) as in loss_mom_exact."""
    h = np.asarray(h, dtype=np.float64)
    shape = np.broadcast(h, n, x0, q[0]).shape
    mx = np.broadcast_to(np.asarray(x0, dtype=np.float64), shape).copy()
    V = np.broadcast_to(np.asarray(V0, dtype=np.float64), shape).copy()
    for qt in q:
        a = 1 - qt * h
        mx = a * mx
        V = a * a * V + qt * qt * n
    return 0.5 * h * (mx ** 2 + V)


def propagate(qblk, L, h, n, X0, V0, beta=0.9, momentum=True):
    """Continuum propagation with piecewise-constant per-step gains qblk[k] (shape (K, ...)) over blocks of L steps:
        m ← m e^{-hqL},  V ← V e^{-2hqL} + f(z) q n/(2h) (1 - e^{-2hqL}),  z = q h  (f = closed-loop factor if momentum).
    X0 = m² at the start, V0 the starting variance. Returns (m², V) at the end."""
    E = np.asarray(X0, dtype=np.float64) * 1.0
    V = np.asarray(V0, dtype=np.float64) * 1.0
    for qk in qblk:
        a = 2 * h * qk * L
        dec = np.exp(-a)
        one_m = -np.expm1(-a)
        f = closed_loop_factor(np.minimum(qk * h, 0.97 * ZC), beta).reshape(np.shape(qk * h)) if momentum else 1.0
        E = E * dec
        V = V * dec + f * qk * n / (2 * h) * one_m
    return E, V
