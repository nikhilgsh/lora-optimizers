import numpy as np
import pytest

from lora_playground.trunc_deteq import (
    Nodes,
    _phi_two,
    count_above,
    j_small,
    kl_score,
    nys_traces,
    rbar,
    solve_w_path,
    trunc_mc,
    trunc_traces,
)


def _lam(d, alpha=1.0):
    lam = np.arange(1, d + 1, dtype=np.float64) ** -alpha
    return lam / lam.mean()


def _sample(lam, n, seed):
    Z = np.random.default_rng(seed).standard_normal((n, lam.size)) * np.sqrt(lam)
    return Z.T @ Z / n


@pytest.mark.parametrize("gamma", [4.0, 1.0, 0.25])
def test_count_matches_sample(gamma):
    d = 256
    lam = _lam(d)
    n = int(d / gamma)
    s = np.concatenate([np.linalg.eigvalsh(_sample(lam, n, sd)) for sd in range(4)])
    for x in (0.1, 0.7, 2.0):
        assert abs(count_above(x, lam, n) - np.sum(s > x) / 4) < 2.5


def test_two_resolvent_equivalent():
    # tr(T R(z1) T R(z2)) of the sample covariance vs the two-resolvent deterministic equivalent, off the axis
    d, n = 300, 600
    lam = _lam(d, 0.7)
    z = np.array([1.0 + 0.6j, 0.4 - 0.5j])
    w = np.array([solve_w_path(np.array([zz]), lam, n)[0] for zz in z])
    nd = Nodes(z=z, wt=np.ones(2), w=w)
    pred = _phi_two(nd, nd, lam, n, lam, lam)[0, 1]
    mc = []
    for sd in range(6):
        S = _sample(lam, n, sd)
        R1 = np.linalg.inv(S - z[0] * np.eye(d))
        R2 = np.linalg.inv(S - z[1] * np.eye(d))
        mc.append(np.trace(lam[:, None] * R1 @ (lam[:, None] * R2)))
    assert abs(pred - np.mean(mc)) / abs(pred) < 0.01
    # first order: tr(T R) vs sum lam rbar
    S = _sample(lam, n, 9)
    tr1 = np.trace(lam[:, None] * np.linalg.inv(S - z[0] * np.eye(d)))
    assert abs(np.sum(lam * rbar(nd, lam)[0]) - tr1) / abs(tr1) < 0.01


@pytest.mark.parametrize("rule", ["top", "kl"])
def test_noiseless_limit(rule):
    # gamma -> 0: S -> T, the window is T's own spectrum; A = diag(t phi(lam)) exactly
    d, k, delta = 128, 16, 0.01
    lam = _lam(d)
    tref = lam + 0.01
    tr = trunc_traces(lam, tref, 1e-5, delta, k, rule)
    mu = delta * lam.mean()
    c = lam.mean() + mu
    score = (lam + mu) / c if rule == "top" else kl_score((lam + mu) / c)
    idx = np.argsort(-score)[:k]
    phi = np.full(d, 1.0 / c)
    phi[idx] = 1.0 / (lam[idx] + mu)
    a = tref * phi
    assert abs(tr.trA - a.sum()) / a.sum() < 0.02
    assert abs(tr.trA2 - np.sum(a * a)) / np.sum(a * a) < 0.03


@pytest.mark.parametrize("gamma,delta", [(1.0, 1e-3), (4.0, 1e-2), (0.25, 0.1)])
def test_matches_monte_carlo(gamma, delta):
    d, k = 256, 32
    lam = _lam(d)
    tref = lam + 0.01
    mc = trunc_mc(lam, tref, gamma, [delta], k, rules=("kl", "top"), n_S=3, seed=1)
    for rule in ("kl", "top"):
        jT, jF = j_small(trunc_traces(lam, tref, gamma, delta, k, rule), tref)
        assert abs(jT - mc[(delta, rule, "JT")][0]) < 0.01
        assert abs(jF - mc[(delta, rule, "JF")][0]) < 0.01


def test_nys_surrogate_noiseless():
    # gamma -> 0: Qh^{-1} = phi(T) with phi = (rho + nu) / (c (rho^2 + nu)), rho = (lam + mu) / c
    d, ell, delta = 128, 20, 0.01
    lam = _lam(d)
    tref = lam + 0.01
    tr, nu = nys_traces(lam, tref, 1e-6, delta, ell)
    mu = delta * lam.mean()
    c = lam.mean() + mu
    rho = (lam + mu) / c
    assert abs(np.sum(rho / (rho + nu)) - ell) < 0.05
    a = tref * (rho + nu) / (c * (rho**2 + nu))
    assert abs(tr.trA - a.sum()) / a.sum() < 1e-3
    assert abs(tr.trA2 - np.sum(a * a)) / np.sum(a * a) < 1e-3
