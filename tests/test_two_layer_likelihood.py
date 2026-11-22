"""scripts/diag/two_layer_likelihood.py scoring on planted two-layer matrix-normal data (CPU)."""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "diag"))
import two_layer_likelihood as tl  # noqa: E402


def _spd(n, seed, kappa=10.0):
    g = torch.Generator().manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
    return (U * torch.logspace(0, math.log10(kappa), n, dtype=torch.float64)) @ U.T


def _planted(m, d, r, rho, seed):
    """H_i = [G_L | G_H] ~ MN(0, P, Q̃) with a cross block of strength rho (rho = 0: independent layers, shared P)."""
    P = _spd(d, seed)
    QL, QH = _spd(r, seed + 1, 4.0), _spd(r, seed + 2, 4.0)
    g = torch.Generator().manual_seed(seed + 3)
    R = torch.linalg.qr(torch.randn(r, r, generator=g, dtype=torch.float64))[0]
    C = rho * torch.linalg.cholesky(QL) @ R @ torch.linalg.cholesky(QH).T
    Q = torch.cat([torch.cat([QL, C], 1), torch.cat([C.T, QH], 1)], 0)
    Z = torch.randn(m, d, 2 * r, generator=g, dtype=torch.float64)
    H = (torch.linalg.cholesky(P) @ Z @ torch.linalg.cholesky(Q).T).float()
    return H[..., :r].contiguous(), H[..., r:].contiguous(), P, QL, QH, Q


def test_cross_block_gain_positive_and_null_zero():
    m, d, r = 256, 10, 3
    GL, GH, P, QL, QH, Q = _planted(m, d, r, 0.6, 0)
    ll, its = tl.pair_ll(GL, GH, delta=0.0, shift=32, iters=200)
    g = tl.gains(ll)
    expect = -0.5 * d * torch.logdet(torch.linalg.solve(torch.block_diag(QL, QH), Q)).item()
    assert abs(g["c-b"]["mean"] - expect) < 0.25 * expect, (g["c-b"], expect)
    assert abs(g["c0-b0"]["mean"]) < 4 * g["c0-b0"]["se"] + 0.5, g["c0-b0"]
    assert g["b-a"]["mean"] > 0          # shared P is true: one P beats two
    assert g["vc-vb"]["mean"] > 0        # the planted cross dependence is also visible to the vertical d-side cross block
    assert all(torch.isfinite(v).all() for v in ll.values())


def test_no_cross_block_gives_no_gain():
    GL, GH, *_ = _planted(256, 10, 3, 0.0, 5)
    g = tl.gains(tl.pair_ll(GL, GH, delta=0.0, iters=200)[0])
    assert g["c-b"]["mean"] < 3 * g["c-b"]["se"] + 0.1, g["c-b"]


def test_directional_shared_energy():
    """Same d-side factor and correlated per-sample scale -> adjacent ρ ~ 1 and positive energy corr; shift null ~ 0."""
    m, d, r = 256, 16, 4
    GL, GH, *_ = _planted(m, d, r, 0.0, 9)
    s = torch.exp(torch.randn(m, generator=torch.Generator().manual_seed(1)))[:, None, None]
    GL, GH = GL * s, GH * s
    GF = torch.randn(m, d, r, generator=torch.Generator().manual_seed(2))
    D = tl.directional(GL, GH, GF, shift=32)
    assert D["adj|eig"]["spearman"] > 0.8 and D["adj|all"]["spearman"] > 0.6
    assert D["adj|rand"]["corr"]["med"] > 0.4
    assert abs(D["adj|rand"]["corr_shift"]["med"]) < 0.2
    assert abs(D["far|rand"]["corr"]["med"]) < 0.2
