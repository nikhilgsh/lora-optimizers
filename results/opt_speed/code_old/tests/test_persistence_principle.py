import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "diag"))
from persistence_principle import compare, p_own, p_x, pooled_pi, window_stats  # noqa: E402
from persistence_replay import dense_metric, proj_energy, r_grams  # noqa: E402


def _traj(steps, kind, J=6, d=5, seed=0):
    """Steps in a basis where direction j is coordinate j (rows = directions, d coordinates each)."""
    g = np.random.default_rng(seed)
    if kind == "line":
        s = np.ones((steps, J, d))
    else:
        s = g.standard_normal((steps, J, d))
    return s


def _arm(s, win):
    """Fake replay arm in the analysis' format, basis = identity: e_t,j and boundary displacements."""
    T = s.shape[0]
    X = np.concatenate([np.zeros_like(s[:1]), np.cumsum(s, 0)])[::win]        # boundaries
    Nd = {(a, b): ((X[b] - X[a]) ** 2).sum(-1) for a in range(len(X)) for b in range(a + 1, len(X))}
    return (s ** 2).sum(-1), Nd


def test_persistence_limits():
    for kind, lo, hi in (("line", 0.999, 1.001), ("walk", 0.3 / 32, 3.0 / 32)):
        e, Nd = _arm(_traj(32, kind, J=50, d=20), 8)
        N, E = window_stats(e, Nd, 8, 4)
        pi = pooled_pi(N, E, 32)
        assert lo < np.median(pi) < hi, (kind, np.median(pi))
        assert np.all(pi <= 1 + 1e-9)


def test_own_pi_weighting_is_basis_free_total():
    e, Nd = _arm(_traj(16, "walk"), 8)
    N, E = window_stats(e, Nd, 8, 2)
    assert np.isclose(p_x(pooled_pi(N, E, 16), E.sum(0)), p_own(N, E, 16))


def test_compare_prefers_energy_on_persistent_directions():
    # directions 0..2 persistent (line), 3..5 random walk; arm 1 puts more energy on the persistent half
    T, win = 32, 8
    base = np.concatenate([_traj(T, "line", J=3), _traj(T, "walk", J=3, seed=1)], 1)
    w1 = np.array([2, 2, 2, 1, 1, 1.0])[None, :, None]
    w2 = np.array([1, 1, 1, 2, 2, 2.0])[None, :, None]
    arms = []
    for w in (w1, w2):
        e, Nd = _arm(base * w, win)
        z = {"E_rA": e[:, None, :], "lam_rA_0": np.arange(6, 0, -1.0)}
        arms.append((z, {}, {("rA", 0): Nd}))
    res = compare(arms[0], arms[1], ("rA",), win, T)
    r = res[("rA", 8)][0]
    assert r["pool1"] / r["pool2"] > 1.5 and r["oth1"] / r["oth2"] > 1.5 and r["time1"] / r["time2"] > 1.5


def test_r_grams_match_dense_metric():
    torch.manual_seed(0)
    r, din, dout, k = 4, 7, 6, 3
    A, B = torch.randn(r, din, dtype=torch.float64), torch.randn(dout, r, dtype=torch.float64)
    mk = lambda d: (torch.rand(d, dtype=torch.float64) + 0.5, torch.linalg.qr(torch.randn(d, k, dtype=torch.float64))[0],
                    torch.rand(k, dtype=torch.float64) * 3 + 0.1)
    sA, sB = mk(din), mk(dout)
    CB, CA = r_grams(A, B, sA, sB)
    assert torch.allclose(CB, B.T @ dense_metric(*sB) @ B, atol=1e-10)
    assert torch.allclose(CA, A @ dense_metric(*sA) @ A.T, atol=1e-10)


def test_proj_energy_sums_to_frobenius():
    torch.manual_seed(1)
    r, din, dout = 3, 5, 4
    q = lambda n: torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))[0]
    b = dict(rA=q(r), rB=q(r), dA=q(din), dB=q(dout))
    dA, dB = torch.randn(r, din, dtype=torch.float64), torch.randn(dout, r, dtype=torch.float64)
    e = proj_energy(dA, dB, b)
    for k, x in (("rA", dA), ("dA", dA), ("rB", dB), ("dB", dB)):
        assert torch.isclose(e[k].sum(), x.pow(2).sum())
    assert e["rA"].shape == (r,) and e["dA"].shape == (din,) and e["rB"].shape == (r,) and e["dB"].shape == (dout,)
