"""CPU checks of scripts/diag/dside_kl_fit.py scoring: KL(T‖T)=0, KL(T‖diag T) >= KL(T‖orc_k) >= 0, an exact
diag + rank-k truth is recovered by orc_k, and the chain overlaps are 1 for identical matrices."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "diag"))
from dside_kl_fit import chain_scores, score_side  # noqa: E402


def _truth(d=48, k=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    D = torch.rand(d, generator=g, dtype=torch.float64) * 3 + 0.5
    V = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))[0]
    R = torch.eye(d, dtype=torch.float64) + (V * torch.tensor([30.0, 10.0, 0.2, 0.05][:k], dtype=torch.float64)) @ V.T
    return D.sqrt()[:, None] * R * D.sqrt()[None], D, V


def test_score_side_orderings_and_recovery():
    T, D, V = _truth()
    out = score_side(T, (D, None, None), 1e-9, T, T * 1.0, k=4)
    assert abs(out["kl_self"]) < 1e-8
    assert out["kl_diagT"] >= out["kl_orc4"] >= -1e-9
    assert out["kl_orc4"] < 0.2 * out["kl_diagT"]      # constructive fit (diag(T)-whitened), not the KL optimum
    assert abs(score_side(T, (D, None, None), 1e-9, k=48)["kl_orc48"]) < 1e-8     # k = d is exact
    assert abs(out["split_kl"]) < 1e-8
    out2 = score_side(T, (D, None, None), 1e-9, k=1)
    assert out2["kl_diagT"] >= out2["kl_orc1"] > out["kl_orc4"]
    # nys = exact metric: closes everything
    out3 = score_side(T, (T.diagonal(), torch.zeros(48, 1, dtype=torch.float64), torch.ones(1, dtype=torch.float64)),
                      1e-9, k=4)
    assert abs(out3["closed_nys"]) < 1e-6           # U(K-1)Uᵀ = 0: nys is diag(T), closes 0


def test_chain_identical():
    T, _, _ = _truth(d=300, k=4)
    c = chain_scores({"Sx": T, "Sw": T, "G": T, "T": T}, 1e-6)
    for key in ("Sx|Sw", "Sw|G", "Sx|G", "G|T"):
        assert abs(c[key]["kl_ab"]) < 1e-8 and abs(c[key]["ov32"] - 1) < 1e-6


def test_snr_closed_form_matches_rside_streamsnr():
    from dside_snr import snr_dirs
    from rside_snr import StreamSNR
    g = torch.Generator().manual_seed(1)
    r, d, M = 3, 10, 40
    mean = torch.randn(r, d, generator=g, dtype=torch.float64)
    G = [mean + 2 * torch.randn(r, d, generator=g, dtype=torch.float64) for _ in range(M)]
    E = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))[0]
    H, S = sum(x.T @ x for x in G), sum(G)
    ss = StreamSNR()
    for x in G:
        ss.add((x @ E).T)                    # rows = directions e_j, each p_j = g e_j ∈ R^r
    ref = ss.result()[0]
    assert torch.allclose(snr_dirs(H, S, M, 1, E), ref, rtol=1e-9, atol=1e-12)
    assert torch.allclose(snr_dirs(H, S, M, 32, E), 32 * ref, rtol=1e-9, atol=1e-12)


def test_step_err_identities():
    from dside_step_err import cos, op_error, psd_pow
    T, D, _ = _truth(d=40, k=4)
    T14, WT = psd_pow(T, 0.25), psd_pow(T, -0.5)
    e = op_error(T14, psd_pow(3.0 * T, -0.5))          # M ∝ T: E ∝ I
    assert e["sd_log"] < 1e-8 and e["out2"] == 0
    assert op_error(T14, psd_pow(torch.diag(T.diagonal()), -0.5))["sd_log"] > 0.1
    G = torch.randn(5, 40, dtype=torch.float64)
    assert abs(1 - cos(G @ psd_pow(2 * T, -0.5), G @ WT)) < 1e-12
