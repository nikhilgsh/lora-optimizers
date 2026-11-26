import numpy as np
import pytest

from lora_playground.polar_deteq import cross_kernel, deteq_from_spectrum, j_w, polar_deteq, polar_mc


def _spd(d, rng, alpha=1.0):
    O, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return (O * np.arange(1, d + 1) ** -alpha) @ O.T


@pytest.mark.parametrize("r", [2, 16, 48, 64])
def test_cross_kernel_isotropic_exact(r):
    # A = c I: E[g^T (GG^T)^{-1/2} (c GG^T)^{-1/2} g] = (r/d) / sqrt(c) exactly.
    d, c = 64, 2.5
    h = cross_kernel(np.full(d, c), r)
    np.testing.assert_allclose(h, r / d / np.sqrt(c), rtol=1e-8)


@pytest.mark.parametrize("r", [3, 32, 64])
def test_qhat_proportional_to_T_gives_zero(r):
    rng = np.random.default_rng(0)
    T = _spd(64, rng)
    p = polar_deteq(T, 3.0 * T, r)
    assert abs(p.J) < 1e-8 and abs(p.J_w) < 1e-10
    mc = polar_mc(T, 3.0 * T, r, n_draws=2)
    assert abs(mc["J"]) < 1e-10


def test_small_rho_limit_recovers_J_w():
    rng = np.random.default_rng(1)
    d = 4000
    a = np.exp(0.8 * rng.standard_normal(d))
    w = np.exp(0.8 * rng.standard_normal(d))
    p = deteq_from_spectrum(a, w, r=2)
    assert abs(p.J - p.J_w) < 2e-3 * p.J_w


def test_J_w_matches_trace_form():
    rng = np.random.default_rng(2)
    T = _spd(40, rng)
    Qh = np.diag(np.diag(T))
    assert abs(polar_deteq(T, Qh, 10).J_w - j_w(T, Qh)) < 1e-10


def test_full_rank_norm_exact():
    # r = d: ||Delta(Qh)||^2 = tr(T Qh^-2) deterministically.
    rng = np.random.default_rng(3)
    T = _spd(32, rng)
    Qh = np.diag(np.diag(T))
    p = polar_deteq(T, Qh, 32)
    Qi = np.linalg.inv(Qh)
    np.testing.assert_allclose(p.norm_Q, np.trace(T @ Qi @ Qi), rtol=1e-10)


@pytest.mark.parametrize("rho", [0.125, 0.5, 1.0])
def test_matches_monte_carlo_noncommuting(rho):
    rng = np.random.default_rng(4)
    d = 64
    T = _spd(d, rng, 0.8) * np.sqrt(np.outer(*(2 * [np.exp(rng.standard_normal(d))])))
    T = 0.5 * (T + T.T)
    Qh = np.diag(np.diag(T))
    r = int(rho * d)
    p = polar_deteq(T, Qh, r)
    mc = polar_mc(T, Qh, r, n_draws=40, seed=5)
    assert abs(p.J - mc["J"]) < 0.03 * p.J + 4 * mc["J_se"]
    for key in ("num", "norm_Q", "norm_T"):
        assert abs(getattr(p, key) - mc[key]) < 0.03 * abs(mc[key])
