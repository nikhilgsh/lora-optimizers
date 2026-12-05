"""Per-mode linear-decay model (previews/linearized_polar_nqm.md §8b) and the implemented polar scalar map.

Used by scripts/diag/permode_curvature.py; the derivation of the decay formulas is in that script's docstring.

Per-step multipliers m_t (t = 0..L-1) of the checkpoint's learning rate; a mode with per-step contraction λ at the
full rate (an eigenvalue of P^½ G P^½, P the step Jacobian at the checkpoint, so λ already contains the rate) and
per-step noise variance c (Var⟨g_B, u⟩ along the mode's parameter direction u) evolves as

    z_{t+1} = (1 - m_t λ) z_t - m_t ξ_t,   Var ξ_t = c,      loss ℓ = ½ λ z².

`decay_factors` returns A(λ) = Π_t (1 - m_t λ) and N(λ) = Σ_t m_t² Π_{s>t} (1 - m_s λ)², so that
E z_L² = A² z_0² + c N exactly (independent noise, any z_0). In loss units, with b = ⟨ḡ, u⟩ = λ z_0:

    removed(L) = ℓ_0 - E ℓ_L = b² φ_b(λ) - c φ_n(λ),   φ_b = (1 - A²)/(2λ),   φ_n = ½ λ N.
"""
from __future__ import annotations

import numpy as np


def linear_decay(L: int) -> np.ndarray:
    """m_t = 1 - t/L, t = 0..L-1 (the first decay step at the full rate, the last at 1/L)."""
    return 1.0 - np.arange(L, dtype=np.float64)/L


def constant(L: int) -> np.ndarray:
    return np.ones(L, dtype=np.float64)


def decay_factors(lam, mult):
    """A(λ), N(λ) for every λ in `lam` (any shape) under the multipliers `mult` (exact discrete recursion)."""
    lam = np.asarray(lam, np.float64)
    A = np.ones_like(lam)
    N = np.zeros_like(lam)
    for m in np.asarray(mult, np.float64):
        f = 1.0 - m*lam
        A = A*f
        N = N*f*f + m*m
    return A, N


def phi_bias(lam, mult):
    """(1 - A²)/(2λ): loss removed per unit b² (λ -> 0 limit Σ m_t)."""
    lam = np.asarray(lam, np.float64)
    A, _ = decay_factors(lam, mult)
    small = np.abs(lam) < 1e-12
    return np.where(small, np.sum(mult), (1 - A*A)/(2*np.where(small, 1.0, lam)))


def phi_noise(lam, mult):
    """½ λ N: loss added by the injected noise per unit c."""
    lam = np.asarray(lam, np.float64)
    _, N = decay_factors(lam, mult)
    return 0.5*lam*N


def stationary_floor(lam):
    """Loss per unit c of a mode equilibrated at the full constant rate: ½ λ · 1/(λ(2 - λ)) = 1/(2(2 - λ))."""
    lam = np.asarray(lam, np.float64)
    return 1.0/(2.0*(2.0 - lam))


def removed(b2, c, lam, mult):
    """Per-mode loss removed b² φ_b(λ) - c φ_n(λ) (arrays broadcast)."""
    return np.asarray(b2)*phi_bias(lam, mult) - np.asarray(c)*phi_noise(lam, mult)


def quadrature(nodes, weights, norm2, f):
    """Gauss-rule estimate of v0ᵀ f(H) v0 = |v0|² Σ_j w_j f(θ_j) from a Lanczos run started at v0."""
    return float(norm2*np.sum(np.asarray(weights)*f(np.asarray(nodes))))


def polar_express_scalar(x, nsteps, safety=1.05):
    """The scalar map p and p' of `optim._polar_express_gram_batched(X, nsteps, pre_norm='none')` (safety_factor
    default 1.05) on a singular value x of its input: x / safety, then the quintics of
    `_polar_express_horizon_coeffs(nsteps)`. float64."""
    from .optim import _polar_express_horizon_coeffs
    h = np.asarray(x, np.float64)/safety
    d = np.full_like(h, 1.0/safety)
    for a, b, c in _polar_express_horizon_coeffs(nsteps):
        d = d*(a + 3*b*h**2 + 5*c*h**4)
        h = a*h + b*h**3 + c*h**5
    return h, d
