import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "diag"))
import cross_layer_structure as cls  # noqa: E402


def _rot(r, g):
    q, _ = torch.linalg.qr(torch.randn(r, r, generator=g, dtype=torch.float64))
    return q


def test_procrustes_recovers_rotation_and_nulls_are_flat():
    g = torch.Generator().manual_seed(0)
    M, d, r = 128, 24, 6
    Ga = torch.randn(M, d, r, generator=g)
    R0 = _rot(r, g)
    Gb = Ga @ R0.float() + 0.3 * torch.randn(M, d, r, generator=g)
    out = cls.procrustes_scores(Ga, Gb, accum=4, delta=1e-4, shift=32)
    assert out["ov_R_folds"] > 0.95
    assert out["corr_R"] > 0.9
    assert abs(out["corr_R_on_null"]) < 0.15
    assert abs(out["corr_Rnull"]) < 0.6         # a random rotation: corr_R x tr(R_randᵀ R0)/r, spread ~ 1/sqrt(r)
    assert abs(out["corr_I"]) < 0.5
    # iid members carry no within-member dependence, so share ~ 1 whenever I_db > 0: test the information itself
    assert out["I_db_R"] > 10 and abs(out["I_db_I"]) < 3 and abs(out["I_db_Rnull"]) < 3
    assert out["corr_insample"] >= out["corr_R"] - 1e-9


def test_rotation_free_coupling_matches_identity():
    g = torch.Generator().manual_seed(1)
    M, d, r = 64, 16, 4
    Ga = torch.randn(M, d, r, generator=g)
    Gb = Ga + 0.2 * torch.randn(M, d, r, generator=g)
    out = cls.procrustes_scores(Ga, Gb, accum=4, delta=1e-4, shift=32,
                                R_tok={0: torch.eye(r, dtype=torch.float64), 1: torch.eye(r, dtype=torch.float64)},
                                R_fac=torch.eye(r, dtype=torch.float64))
    assert out["ov_R_tok"] > 0.95 and out["ov_R_fac"] > 0.95
    assert abs(out["corr_tok"] - out["corr_I"]) < 1e-9
    assert abs(out["share_I"] - out["share_tok"]) < 1e-6


def test_factor_map_exact_when_factors_are_related():
    g = torch.Generator().manual_seed(2)
    r, din, dout = 4, 12, 10
    AL, BL = torch.randn(r, din, generator=g), torch.randn(dout, r, generator=g)
    Mm = torch.randn(r, r, generator=g)
    AH, BH = Mm @ AL, BL @ Mm.T            # z^H = Mm z^L ; e^H = B_Hᵀ δ = Mm B_Lᵀ δ = Mm e^L
    assert torch.allclose(cls.factor_map((AL, BL), (AH, BH), "B"), Mm.double(), atol=1e-8)
    assert torch.allclose(cls.factor_map((AL, BL), (AH, BH), "A"), Mm.double(), atol=1e-8)


def test_spectrum_low_rank_coupling():
    g = torch.Generator().manual_seed(3)
    M, D = 128, 400
    s = torch.randn(M, 2, generator=g, dtype=torch.float64)
    Xa = s @ torch.randn(2, D, generator=g, dtype=torch.float64) * 3 + torch.randn(M, D, generator=g, dtype=torch.float64)
    Xb = s @ torch.randn(2, D, generator=g, dtype=torch.float64) * 3 + torch.randn(M, D, generator=g, dtype=torch.float64)
    out = cls.spectrum_scores(Xa @ Xa.T, Xb @ Xb.T, ks=(1, 2, 8), shift=32)
    assert out["xf_top2"] > 0.8 and out["cka"] > 0.3
    assert abs(out["cka_null"]) < 0.1
    assert out["in_top2"] > 0.9      # (the null concentrates too: in-sample fractions inherit the marginal spikes)
    # singular values from Grams equal the direct SVD of the centered cross-covariance
    F = torch.arange(0, M, 2)
    s2, Pa, Pb = cls.xcov_fit((Xa @ Xa.T)[F][:, F], (Xb @ Xb.T)[F][:, F])
    Xac, Xbc = Xa[F] - Xa[F].mean(0), Xb[F] - Xb[F].mean(0)
    direct = torch.linalg.svdvals(Xac.T @ Xbc).square()
    assert torch.allclose(s2[:5], direct[:5], rtol=1e-6)
    U = Xac.T @ Pa
    assert torch.allclose(U[:, :3].T @ U[:, :3], torch.eye(3, dtype=torch.float64), atol=1e-6)


def test_token_stats_shared_d_side():
    g = torch.Generator().manual_seed(4)
    d, r, T, n_mb = 16, 4, 50, 40
    ts = cls.TokenStats(n_mb)
    ts.bind({(0, "B"): ("0-1", 0, "o_proj"), (1, "B"): ("0-1", 1, "o_proj"),
             (2, "A"): ("0-1", 0, "q_proj"), (3, "A"): ("0-1", 1, "q_proj")})
    Mrot = _rot(r, g).float()
    for _ in range(n_mb):
        u = torch.randn(T, d, generator=g)
        uH = u + 0.2 * torch.randn(T, d, generator=g)
        v = torch.randn(T, r, generator=g)
        ts(1, "B", v @ Mrot, uH)            # layer H arrives first: (z, e) = (v^H, u^H)
        ts(0, "B", v, u)
        ts(3, "A", uH, torch.randn(T, r, generator=g))
        ts(2, "A", u, torch.randn(T, r, generator=g))
    ex = ts.export()
    x = ex["0-1|0|o_B"]
    sc = cls.token_scores(x, ks=(1, 4))
    assert sc["cos_mean"] > 0.9 and sc["cos_q50"] > 0.9 and abs(sc["cos_null_mean"]) < 0.1
    assert sc["rv_tok"] > 0.8 and sc["rv_tok_null"] < 0.1
    assert sc["ov4"] > sc["ov4_chance"]
    Rw, Ru = cls.tok_rotations(x)
    assert cls.overlap(Rw[0], Mrot.double()) > 0.95          # v^H = v^L Mrot: polar(Σ w v^Lᵀ v^H) = Mrot
    assert x["n"] == n_mb and x["ntok"]["0"] + x["ntok"]["1"] == n_mb * T
    try:
        ts(0, "B", v, u)                    # layer L without its L+1 partner
        raise AssertionError("order check did not fire")
    except AssertionError as err:
        assert "arrived before" in str(err)


def test_hist_quantiles():
    h = torch.zeros(cls.NBIN, dtype=torch.float64)
    h[150] = 1.0                            # bin of cos in [0.5, 0.51)
    q = cls.hist_quantiles(h)
    assert all(abs(v - 0.505) < 1e-9 for v in q)


def test_msign_blockwise_when_column_spaces_orthogonal():
    g = torch.Generator().manual_seed(5)
    M, d, r = 64, 20, 3
    Ga = torch.zeros(M, d, r)
    Gb = torch.zeros(M, d, r)
    Ga[:, :10] = torch.randn(M, 10, r, generator=g)      # disjoint row supports -> g_Lᵀ g_H = 0
    Gb[:, 10:] = torch.randn(M, 10, r, generator=g)
    out = cls.msign_compare(Ga, Gb, group=8, shift=8)
    assert out["msign_cos"] > 1 - 1e-5 and out["sv_dev"] < 1e-5
    Gc = Ga.clone()                                      # identical blocks: stacked msign differs from blockwise
    out2 = cls.msign_compare(Ga, Gc, group=8, shift=8)
    assert out2["msign_cos"] < 0.8 and out2["sv_dev"] > 0.1


def test_gram_of_and_trace_ratio():
    g = torch.Generator().manual_seed(6)
    G = torch.randn(10, 7, 3, generator=g)
    X = G.reshape(10, -1)
    assert torch.allclose(cls.gram_of(G, chunk=5), X @ X.T, atol=1e-4)
    M, d, r = 128, 24, 6
    Ga = torch.randn(M, d, r, generator=g)
    Gb = Ga + 0.1 * torch.randn(M, d, r, generator=g)
    out = cls.procrustes_scores(Ga, Gb, accum=4, delta=1e-4, shift=32, shares=False)
    assert out["trfrac"] > 0.95 and out["nucfrac"] > 0.95       # C ∝ I: the Kronecker block sees all of it
    Gr = Ga @ _rot(r, g).float()
    out = cls.procrustes_scores(Ga, Gr, accum=4, delta=1e-4, shift=32)
    assert out["nucfrac"] > 0.95 and out["trfrac"] < 0.8
    assert out["sep_cosL_R"] > 0.99 and out["xmag_R"] > 0.9   # rotated: cross block = the member's own d-side moment


def test_svd_align_shared_left_rotated_right():
    g = torch.Generator().manual_seed(7)
    M, d, r = 64, 30, 6
    u = torch.randn(d, generator=g)
    s = torch.randn(M, 1, 1, generator=g).abs() + 1
    v = torch.randn(r, generator=g)
    Ga = s * torch.outer(u, v)[None] + 0.05 * torch.randn(M, d, r, generator=g)
    Gb = s * torch.outer(u, v @ _rot(r, g).float())[None] + 0.05 * torch.randn(M, d, r, generator=g)
    out = cls.svd_align(Ga, Gb, group=8, k=1, shift=8)
    assert out["teon_u1"] > 0.99 and out["teon_u1_ceil"] > 0.99
    assert out["teon_v1"] < out["teon_v1_ceil"]
