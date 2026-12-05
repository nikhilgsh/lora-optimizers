"""CPU checks of scripts/diag/cross_layer_fit.py: independent members give debiased cross information ~0 and a shared
component gives a positive one; per-block normalization leaves the cross information unchanged at δ = 0; reusing a
target's own truth closes 1; the RV coefficient is rotation-invariant in the rank index while the r-contracted cross
information is not (the caveat the summary states); the case labels match the gathered stack."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "diag"))
from cross_layer_fit import (case_pairs, corr_borrow, cross_info, dampn, normalize, reuse_pairs, reuse_scores,  # noqa: E402
                             rv, score_stack, spec_for)

DT = torch.float64


def _spd(d, seed, k=3):
    g = torch.Generator().manual_seed(seed)
    V = torch.randn(d, k, generator=g, dtype=DT)
    return torch.diag(torch.rand(d, generator=g, dtype=DT) + 0.5) + V @ V.T


def _accumulate(G):
    """G: (M, d, r) microbatch member stacks -> H halves, S halves (S: d x r), as cross_block_fit.gpu_pass."""
    H = [torch.zeros(G.shape[1], G.shape[1], dtype=DT) for _ in range(2)]
    S = [torch.zeros(G.shape[1], G.shape[2], dtype=DT) for _ in range(2)]
    for i, g in enumerate(G):
        H[i % 2] += g @ g.T
        S[i % 2] += g
    return H, S


def _members(L, d):
    return [(LL, n, d) for LL in (L, L + 1) for n in ("q_A", "gate_A", "o_B", "down_B")]


def test_cross_info_zero_for_blockdiag_and_normalization_invariant():
    T = torch.block_diag(_spd(6, 0), _spd(5, 1))
    I, kd = cross_info(T, [6, 5])
    assert abs(I) < 1e-9 and kd > 0
    C = torch.block_diag(_spd(6, 0), _spd(5, 1))
    C[:6, 6:] = 0.3 * torch.ones(6, 5, dtype=DT) * C.diagonal()[:6, None].sqrt() * C.diagonal()[None, 6:].sqrt() / 3
    C[6:, :6] = C[:6, 6:].T
    I1, _ = cross_info(C, [6, 5])
    Cn, _ = normalize(C, [6, 5])
    I2, _ = cross_info(dampn(Cn, 0.0), [6, 5])
    assert I1 > 1e-3 and abs(I1 - I2) < 1e-9


def test_reuse_self_closes_one_and_corr_borrow_identity():
    T = _spd(8, 3)
    out = reuse_scores(T, T, nys=T)
    assert abs(out["kl_reuse"]) < 1e-9 and abs(out["kl_nys"]) < 1e-9 and out["kl_diag"] > 0
    assert torch.allclose(corr_borrow(T, T), T)


def test_score_stack_independent_vs_shared():
    torch.manual_seed(0)
    d, r, M = 4, 3, 4000
    mem = _members(3, d)
    nmem = len(mem)
    Lw = torch.block_diag(*[torch.linalg.cholesky(_spd(d, 10 + j, k=4)) for j in range(nmem)])  # within-member structure
    G = torch.einsum("ab,mbr->mar", Lw, torch.randn(M, nmem * d, r, dtype=DT))
    H, S = _accumulate(G)
    rows = score_stack(H[0] + H[1], S[0] + S[1], H, S, M, 1, r, 1e-9, mem)
    cross = {x["label"]: x for x in rows if x["kind"] == "cross"}
    assert all(abs(x["cross_share"]) < 0.02 for x in cross.values()), {k: x["cross_share"] for k, x in cross.items()}
    # shared component between o_B(3) and q_A(4): rows aligned in the rank index
    o_idx, q_idx = 2 * d, (4 + 0) * d
    Z = torch.randn(M, d, r, dtype=DT)
    G2 = G.clone()
    G2[:, o_idx:o_idx + d] += 2 * Z
    G2[:, q_idx:q_idx + d] += 2 * Z
    H2, S2 = _accumulate(G2)
    rows2 = score_stack(H2[0] + H2[1], S2[0] + S2[1], H2, S2, M, 1, r, 1e-9, mem)
    c2 = {x["label"]: x for x in rows2 if x["kind"] == "cross"}
    assert c2["o_B(3)->q_A(4)"]["cross_share"] > 0.3
    assert abs(c2["down_B(3)->q_A(4)"]["cross_share"]) < 0.02
    reuse = {x["label"]: x for x in rows2 if x["kind"] == "reuse"}
    assert reuse["q_A(4) from o_B(3)"]["closed_reuse"] > reuse["q_A(4) from down_B(3)"]["closed_reuse"]


def test_rv_rotation_invariant_but_r_contracted_cross_is_not():
    torch.manual_seed(1)
    d, r, M = 5, 6, 3000
    Ga = torch.randn(M, d, r, dtype=DT)
    Q, _ = torch.linalg.qr(torch.randn(r, r, dtype=DT))
    Gb = Ga @ Q                          # the same gradient in a rotated rank basis
    Ka = torch.einsum("mdr,ndr->mn", Ga, Ga)
    Kb = torch.einsum("mdr,ndr->mn", Gb, Gb)
    assert abs(rv(Ka, Kb) - 1) < 1e-9
    Kc = torch.einsum("mdr,ndr->mn", torch.randn(M, d, r, dtype=DT), torch.randn(M, d, r, dtype=DT))
    assert rv(Ka, Kc) < 0.1 and rv(Ka, Kb, shift=32) < 0.1
    assert abs(rv(Ka, Kb, cos=True, offdiag=True) - 1) < 1e-9
    # independent directions sharing only a per-microbatch scale: plain RV picks the scale up, the cos variant does not
    # high dimension (dim >> M): plain RV ≈ 1 for independent members; the modified, cosine RV is ≈ 0
    m, D = 200, 4000
    sc = torch.rand(m, dtype=DT) * 3 + 0.2
    X1, X2 = sc[:, None] * torch.randn(m, D, dtype=DT), sc[:, None] * torch.randn(m, D, dtype=DT)
    K1, K2 = X1 @ X1.T, X2 @ X2.T
    assert rv(K1, K2) > 0.5 and abs(rv(K1, K2, offdiag=True)) < 0.05 and abs(rv(K1, K2, cos=True, offdiag=True)) < 0.05
    # r-contracted joint: aligned (Q = I) shows the coupling, rotated loses most of it
    T_al = torch.einsum("mar,mbr->ab", torch.cat([Ga, Ga], 1), torch.cat([Ga, Ga], 1)) / M + 1e-3 * torch.eye(2 * d,
                                                                                                         dtype=DT)
    T_rot = torch.einsum("mar,mbr->ab", torch.cat([Ga, Gb], 1), torch.cat([Ga, Gb], 1)) / M + 1e-3 * torch.eye(
        2 * d, dtype=DT)
    assert cross_info(T_al, [d, d])[0] > 5 * cross_info(T_rot, [d, d])[0]


def test_labels_match_stack():
    spec = spec_for([3])
    assert list(spec) == ["3-4"] and len(spec["3-4"]) == 8
    names = {(L, n) for L, n, _ in _members(3, 1)}
    for _, _, a, b in case_pairs(3):
        assert a in names and b in names
    for _, _, t, s in reuse_pairs(3):
        assert t in names and s in names
