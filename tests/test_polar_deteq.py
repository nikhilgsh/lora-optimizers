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


# ---- T-weighted geometry <X, Y>_T = tr(X T Y^T) ----

from lora_playground.polar_deteq import _sym_fn, polar_deteq_T, spectrum_A  # noqa: E402


def _msign(X):
    U, _, Vt = np.linalg.svd(X, full_matrices=False)
    return U @ Vt


def _pair_with_spectrum(d, a, rng):
    """(T, Qh) with T random non-commuting and eig(T^{1/2} Qh^{-1} T^{1/2}) = a."""
    T = _spd(d, rng, 0.8)
    O, _ = np.linalg.qr(rng.standard_normal((d, d)))
    Th = _sym_fn(T, np.sqrt)
    Qh = Th @ ((O / a) @ O.T) @ Th
    return T, 0.5 * (Qh + Qh.T)


def test_T_weighted_cancellation_exact():
    # Delta(Qh) T Delta(T)^T = X^{-1/2} X Y^{-1/2}, ||Delta(Qh)||_T^2 = tr(X^{-1} G A^2 G^T), ||Delta(T)||_T^2 = r.
    rng = np.random.default_rng(10)
    d, r = 48, 12
    T, Qh = _pair_with_spectrum(d, np.exp(rng.standard_normal(d)), rng)
    Th = _sym_fn(T, np.sqrt)
    A = Th @ np.linalg.inv(Qh) @ Th
    G = rng.standard_normal((r, d))
    Qm, Tm = _sym_fn(Qh, lambda x: x**-0.5), _sym_fn(T, lambda x: x**-0.5)
    DQ = _msign(G @ Th @ Qm) @ Qm
    DT = _msign(G @ Th @ Tm) @ Tm
    X, Y = G @ A @ G.T, G @ G.T
    np.testing.assert_allclose(DQ @ T @ DT.T, _sym_fn(X, lambda x: x**-0.5) @ X @ _sym_fn(Y, lambda x: x**-0.5),
                               atol=1e-10)
    np.testing.assert_allclose(np.trace(DQ @ T @ DQ.T), np.trace(np.linalg.solve(X, G @ A @ A @ G.T)), rtol=1e-10)
    np.testing.assert_allclose(np.trace(DT @ T @ DT.T), r, rtol=1e-10)


@pytest.mark.parametrize("r", [3, 32, 64])
def test_T_isotropic_A_gives_zero(r):
    p = polar_deteq_T(np.full(64, 0.7), r)
    assert abs(p.J) < 1e-8 and abs(p.J_w) < 1e-12


def test_T_small_rho_limit_is_mean_over_rms():
    rng = np.random.default_rng(11)
    a = np.exp(0.8 * rng.standard_normal(4000))
    p = polar_deteq_T(a, r=2)
    J_w = 1 - a.mean() / np.sqrt((a * a).mean())
    assert abs(p.J_w - J_w) < 1e-12
    assert abs(p.J - J_w) < 2e-3 * J_w


def test_T_equals_frobenius_at_T_identity():
    # With T = I both geometries coincide and A = Qh^{-1}.
    rng = np.random.default_rng(12)
    Qh = _spd(40, rng)
    pf = polar_deteq(np.eye(40), Qh, 10)
    pt = polar_deteq_T(1.0 / np.linalg.eigvalsh(Qh), 10)
    np.testing.assert_allclose([pt.J, pt.num, pt.norm_Q, pt.norm_T], [pf.J, pf.num, pf.norm_Q, pf.norm_T], rtol=1e-10)


def test_T_full_rank_norm_exact():
    # r = d: ||Delta(Qh)||_T^2 = tr(A) deterministically.
    a = np.exp(np.random.default_rng(13).standard_normal(32))
    np.testing.assert_allclose(polar_deteq_T(a, 32).norm_Q, a.sum(), rtol=1e-12)


@pytest.mark.parametrize("rho", [0.125, 0.5, 1.0])
@pytest.mark.parametrize("spec", ["lognormal", "two-level"])
def test_T_matches_monte_carlo(rho, spec):
    rng = np.random.default_rng(14)
    d = 64
    a = np.exp(0.7 * rng.standard_normal(d)) if spec == "lognormal" else np.r_[np.ones(4), np.full(d - 4, 0.3)]
    T, Qh = _pair_with_spectrum(d, a, rng)
    np.testing.assert_allclose(np.sort(spectrum_A(T, Qh)), np.sort(a), rtol=1e-8)
    r = int(rho * d)
    p = polar_deteq_T(a, r)
    mc = polar_mc(T, Qh, r, n_draws=40, seed=15)
    assert abs(p.J - mc["J_T"]) < 0.03 * p.J + 4 * mc["J_T_se"]
    for key, mkey in (("num", "num_T"), ("norm_Q", "norm_Q_T"), ("norm_T", "norm_T_T")):
        assert abs(getattr(p, key) - mc[mkey]) < 0.03 * abs(mc[mkey])


@pytest.mark.parametrize("r", [8, 32])
def test_T_torch_matches_numpy_and_gradient(r):
    import torch
    from lora_playground.polar_deteq import polar_deteq_T_torch
    a = np.exp(0.8 * np.random.default_rng(16).standard_normal(64))
    at = torch.tensor(a, dtype=torch.float64, requires_grad=True)
    J = polar_deteq_T_torch(at, r)
    np.testing.assert_allclose(J.item(), polar_deteq_T(a, r).J, rtol=1e-9, atol=1e-12)
    J.backward()
    for j in (0, 7, 40):
        e = np.zeros_like(a)
        e[j] = 1e-5 * a[j]
        fd = (polar_deteq_T(a + e, r).J - polar_deteq_T(a - e, r).J) / (2 * e[j])
        np.testing.assert_allclose(at.grad[j].item(), fd, rtol=1e-4, atol=1e-9)
