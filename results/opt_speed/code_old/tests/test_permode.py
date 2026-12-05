"""lora_playground.permode: the per-mode linear-decay formulas against a 1-D quadratic simulation, their continuum
limit (§8b of previews/linearized_polar_nqm.md), and the polar-express scalar map against the batched matrix
implementation (CPU)."""
import numpy as np
import pytest
import torch

from lora_playground import permode as pm


@pytest.mark.parametrize("lam,L", [(0.3, 50), (0.02, 562), (2e-4, 562), (5e-3, 300)])
def test_decay_matches_1d_simulation(lam, L):
    """z_{t+1} = (1 - m_t λ) z_t - m_t √c ζ_t from z_0 (many paths): mean ½λz_L² equals ½λ(A² z_0² + c N), and the
    removed loss b² φ_b - c φ_n with b = λ z_0."""
    rng = np.random.default_rng(0)
    n, z0, c = 200_000, 1.7, 0.05
    mult = pm.linear_decay(L)
    z = np.full(n, z0)
    for m in mult:
        z = (1 - m*lam)*z - m*np.sqrt(c)*rng.standard_normal(n)
    loss = 0.5*lam*z*z
    A, N = pm.decay_factors(lam, mult)
    pred = 0.5*lam*(A*A*z0*z0 + c*N)
    se = loss.std()/np.sqrt(n)
    assert abs(loss.mean() - pred) < 4*se
    rem = pm.removed((lam*z0)**2, c, lam, mult)
    assert abs((0.5*lam*z0*z0 - loss.mean()) - rem) < 4*se


def test_continuum_limit_section_8b():
    """Slow modes (mλ ≪ 1): A² -> e^{-u}, φ_n -> G(u)/(2u) with u = λL and G(u) = u² ∫_0^1 x² e^{-ux²} dx. A² carries
    the discrete correction e^{-λ² Σ m_t²} (6.7% at u = 30), so the bias limit is checked only for u <= 4.5."""
    L = 4500
    for u in (0.05, 1.0, 4.5, 30.0):
        lam = u/L
        A, _ = pm.decay_factors(lam, pm.linear_decay(L))
        x = np.linspace(0, 1, 200001)
        G = u*u*np.trapezoid(x*x*np.exp(-u*x*x), x)
        if u <= 4.5:
            assert abs(A*A/np.exp(-u) - 1) < 3e-3
        assert abs(pm.phi_noise(lam, pm.linear_decay(L))/(G/(2*u)) - 1) < 2e-3


def test_stationary_floor_matches_constant_rate():
    lam = np.array([0.5, 0.05, 0.005])
    _, N = pm.decay_factors(lam, pm.constant(20000))
    assert np.allclose(0.5*lam*N, pm.stationary_floor(lam), rtol=1e-6)


def test_polar_express_scalar_matches_matrix_map():
    from lora_playground.optim import _polar_express_gram_batched
    g = torch.Generator().manual_seed(0)
    U, _ = torch.linalg.qr(torch.randn(16, 16, generator=g, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(40, 16, generator=g, dtype=torch.float64))
    s = torch.logspace(-4, 0, 16, dtype=torch.float64)*0.9
    X = (U*s) @ V.T
    for nsteps in (5, 8):
        F = _polar_express_gram_batched(X[None].float(), nsteps=nsteps, pre_norm="none")[0].double()
        got = torch.diagonal(U.T @ F @ V).numpy()
        h, d = pm.polar_express_scalar(s.numpy(), nsteps)
        assert np.allclose(got, h, atol=3e-4)       # fp32 matrix iteration vs float64 scalar
        x = s.numpy()
        eps = 1e-7*x
        fd = (pm.polar_express_scalar(x + eps, nsteps)[0] - pm.polar_express_scalar(x - eps, nsteps)[0])/(2*eps)
        assert np.allclose(d, fd, rtol=1e-4, atol=1e-6)
