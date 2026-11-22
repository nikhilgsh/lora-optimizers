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


def test_q_identity_mean_ll_matches_matnormal_and_kl():
    """mean_ll_q_identity equals the per-sample matrix-normal log-lik with Q = I (mean over samples), and at the
    test-optimal scale the gap between two metrics is -r x the gap in best-scale KL(Sbar‖M)."""
    from nlalib.matnormal import matnormal_loglik
    m, d, r = 50, 6, 3
    G = torch.randn(m, d, r, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    G = torch.linalg.cholesky(_spd(d, 1)) @ G
    Sbar = torch.einsum("mij,mkj->ik", G, G) / (m * r)
    M1, M2 = _spd(d, 2), torch.diag(torch.diagonal(_spd(d, 3)))
    c = 1.7
    ref = matnormal_loglik(G, c * M1, torch.eye(r, dtype=torch.float64)).mean().item()
    assert abs(tl.mean_ll_q_identity(Sbar, M1, r, c) - ref) < 1e-8 * abs(ref)

    def kl(S, M):
        tr = torch.linalg.solve(M, S).diagonal().sum()
        return 0.5 * (d * torch.log(tr / d) + torch.logdet(M) - torch.logdet(S)).item()
    gap = tl.mean_ll_q_identity(Sbar, M1, r) - tl.mean_ll_q_identity(Sbar, M2, r)
    assert abs(gap + r * (kl(Sbar, M1) - kl(Sbar, M2))) < 1e-8 * max(1.0, abs(gap))


def test_whitened_two_stage_gain_and_null():
    """Planted cross block: c'-b' > 0 after per-layer whitening (own and given metrics), i+32 null ~ 0."""
    m, d, r = 256, 10, 3
    GL, GH, P, *_ = _planted(m, d, r, 0.6, 0)
    out = tl.pair_ll_whitened(GL, GH, P.float(), P.float(), delta=0.0, iters=200)
    for k in ("c'-b'I_own", "c'-b'S_own", "c'-b'I_nys", "c'-b'S_nys"):
        assert out[k]["mean"] > 5 * out[k]["se"], (k, out[k])
        assert abs(out[k + "0"]["mean"]) < 4 * out[k + "0"]["se"] + 0.5, (k, out[k + "0"])


def test_normalized_scores_remove_shared_loudness():
    """Static mean directions plus independent noise, times a shared per-microbatch loudness: raw CKA > 0 (through the
    mean), N1 / N2 CKA ~ 0; c-b ~ 0 on normalized data."""
    m, d, r = 192, 8, 3
    g = torch.Generator().manual_seed(4)
    s = torch.exp(torch.randn(m, generator=g))[:, None, None]
    B, A, F = ((2 * torch.randn(1, d, r, generator=g) + torch.randn(m, d, r, generator=g)) * s for _ in range(3))
    raw = tl.cka_pair(B, A)
    assert raw["cka"] > 0.3, raw
    for mode in ("N1", "N2"):
        o = tl.normalized_scores(B, A, F, mode, nysB=torch.eye(d), nysA=torch.eye(d))
        assert abs(o["cka"]) < 0.1 and abs(o["cka_far"]) < 0.1, (mode, o["cka"], o["cka_far"])
        assert o["gains"]["c-b"]["mean"] < 3 * o["gains"]["c-b"]["se"] + 1.0, o["gains"]["c-b"]


def test_far_of_reproduces_llama_nulls_and_generalizes():
    assert tl.far_of(((3, 4), (11, 12))) == {(3, 4): (3, 11), (11, 12): (12, 4)}
    assert tl.far_of(((3, 4), (23, 24))) == {(3, 4): (3, 23), (23, 24): (24, 4)}
