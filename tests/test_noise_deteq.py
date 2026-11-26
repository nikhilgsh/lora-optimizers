import numpy as np
import pytest

from lora_playground.noise_deteq import (
    GEOMETRIES,
    delta_star,
    dtrace,
    j_small_r,
    noise_deteq,
    noise_mc,
    solve_e,
    traces,
    weight_F,
)
from lora_playground.polar_deteq import deteq_from_spectrum


def _lam(d, alpha=1.0):
    lam = np.arange(1, d + 1, dtype=np.float64) ** -alpha
    return lam / lam.mean()


@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("r", [4, 32])
def test_noiseless_matches_polar_deteq(geometry, r):
    # gamma = 0: Qh = T + mu I commutes with T_ref, so A = diag(tref / (lam + mu)), w = F exactly.
    d, delta = 128, 0.05
    lam = _lam(d)
    tref = lam + 0.02
    p = noise_deteq(lam, tref, 0.0, delta, r, geometry)
    q = deteq_from_spectrum(tref / (lam + p.mu), weight_F(lam, tref, geometry), r)
    assert abs(p.J - q.J) < 2e-6
    np.testing.assert_allclose([p.norm_Q, p.num], [q.norm_Q, q.num], rtol=1e-6)
    if geometry == "fro":
        assert abs(p.J_small_r - q.J_w) < 1e-12


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_exact_metric_gives_zero(geometry):
    # gamma -> 0 and delta -> 0 with T_ref = T: Qh = T, A = I, J = 0.
    lam = _lam(96)
    p = noise_deteq(lam, lam.copy(), 0.0, 0.0, 6, geometry)
    assert abs(p.J) < 1e-7 and abs(p.J_small_r) < 1e-12
    # and continuously: small gamma, small delta gives small J
    p2 = noise_deteq(lam, lam.copy(), 1e-5, 1e-6, 6, geometry)
    assert 0 < p2.J < 1e-4


def test_e_matches_marchenko_pastur():
    # T = I, m = 0: e = gamma m_MP with 1/m = 1 - gamma + mu + gamma mu m (MP Stieltjes transform at z = -mu).
    d = 50
    for gamma, mu in [(0.3, 0.1), (2.0, 0.5), (4.0, 0.01)]:
        e = solve_e(np.ones(d), np.ones(d), gamma, mu, np.array([0.0]))[0]
        b = 1 - gamma + mu
        mmp = (-b + np.sqrt(b * b + 4 * gamma * mu)) / (2 * gamma * mu)
        assert abs(e - gamma * mmp) < 1e-12 * max(1, e)


def test_dtrace_is_derivative():
    lam = _lam(80)
    tref = lam + 0.01
    F = weight_F(lam, tref, "fro")
    for m in (0.0, 0.3):
        h = 1e-6 * max(m, 1e-3)
        gp = traces(lam, tref, 1.5, 0.05, m + h, [F])[1][0][0]
        gm = traces(lam, tref, 1.5, 0.05, max(m - h, 0.0), [F])[1][0][0]
        fd = (gp - gm) / (h + min(h, m))
        assert abs(dtrace(lam, tref, 1.5, 0.05, m, F) - fd) < 1e-5 * abs(fd)


def test_traces_match_sampled_metric():
    # tr(F A) and tr(F A^2) of one sampled Qh vs the deterministic equivalents (fluctuations O(1/d)).
    rng = np.random.default_rng(0)
    d, gamma, delta = 400, 1.0, 0.05
    lam = _lam(d)
    tref = lam + 0.01
    n = int(d / gamma)
    Z = rng.standard_normal((n, d)) * np.sqrt(lam)
    S = Z.T @ Z / n
    Qi = np.linalg.inv(S + delta * np.trace(S) / d * np.eye(d))
    F = weight_F(lam, tref, "fro")
    mu = delta * lam.mean()
    g0 = traces(lam, tref, gamma, mu, 0.0, [F])[1][0][0]
    assert abs(np.sum(F * tref * np.diagonal(Qi)) / g0 - 1) < 0.02
    trFA2 = np.einsum("i,i,j,ij->", F, tref, tref, Qi**2)
    assert abs(trFA2 / -dtrace(lam, tref, gamma, mu, 0.0, F) - 1) < 0.08  # one draw: sd ~0.025 at d = 400


@pytest.mark.parametrize("gamma", [2.0, 0.25])
def test_matches_monte_carlo(gamma):
    d, r = 128, 8
    lam = _lam(d)
    tref = lam + 0.01
    deltas = [0.01, 0.3]
    mc = noise_mc(lam, tref, gamma, deltas, r, n_S=6, n_G=8, seed=3, geometries=("fro", "tref"))
    for dl in deltas:
        for g in ("fro", "tref"):
            assert abs(noise_deteq(lam, tref, gamma, dl, r, g).J - mc[dl][g]) < 0.012


def test_delta_star_recovers_reference_damping():
    # n -> inf: the best delta reproduces T_ref = T + cb I, i.e. delta* = cb / mean(lam), and J* -> 0.
    lam = _lam(64)
    cb = 0.03
    ds, js = delta_star(lam, lam + cb, 1e-7, "tref", small_r=True, lo=1e-4, hi=1.0)
    assert abs(ds / (cb / lam.mean()) - 1) < 1e-3 and js < 1e-6
    assert j_small_r(lam, lam + cb, 1e-7, 10 * ds) > js


@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("gamma", [0.1, 1.0, 4.0])
def test_kappa_form_equals_fixed_point_route(geometry, gamma):
    from lora_playground.noise_deteq import small_r_kappa_form

    lam = _lam(100)
    tref = 2.0 * lam + 0.05
    for kappa in (0.05, 0.5, 3.0):
        J, delta = small_r_kappa_form(lam, tref, gamma, kappa, geometry)
        if delta <= 0:
            continue
        assert abs(J - j_small_r(lam, tref, gamma, delta, geometry)) < 1e-10
    # T_ref = T, W = T_ref: J = 1 - sqrt(phi1^2 / phi2 - gamma phi1^2)
    x = lam / (lam + 5.0)  # gamma phi_1 < 1 for every gamma here
    J, _ = small_r_kappa_form(lam, lam, gamma, 5.0, "tref")
    assert abs(J - (1 - np.sqrt(x.mean() ** 2 / np.mean(x * x) - gamma * x.mean() ** 2))) < 1e-12
