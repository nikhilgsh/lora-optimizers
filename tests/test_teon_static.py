"""CPU tests for scripts/diag/teon_static.py: TEON Lemma 4.8 stacking math and the recipe whitening order."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "diag"))
from teon_static import nmap, teon_measures, top_right, unwhiten, whiten  # noqa: E402


def _orth(n, k, g):
    return torch.linalg.qr(torch.randn(n, k, generator=g, dtype=torch.float64))[0].float()


def test_rank_one_shared_right_side_halves_energy():
    # TEON Lemma 4.8: slices a_k sᵀ sharing s; vertical stack pushes s once in total
    g = torch.Generator().manual_seed(0)
    r, d = 8, 32
    s = _orth(d, 1, g)[:, 0]
    a = torch.randn(2, r, generator=g)
    Ms = [(a[k][:, None] * s[None, :])[None] for k in range(2)]
    o = teon_measures(Ms, s)
    assert abs(o["en_pl"].item() - 2) < 1e-4 and abs(o["en_j"].item() - 1) < 1e-4
    assert abs(o["rE"].item() - 0.5) < 1e-4
    a2 = a.norm(dim=1)
    assert abs(o["rN"].item() - (a2.sum() / a2.norm() / 2).item()) < 1e-4   # 1/√2 when ‖a_1‖ = ‖a_2‖


def test_orthogonal_row_spaces_unchanged():
    g = torch.Generator().manual_seed(1)
    r, d = 4, 32
    V = _orth(d, 2 * r, g)
    Ms = [(torch.randn(r, r, generator=g) @ V[:, k * r:(k + 1) * r].T)[None] for k in range(2)]
    s = V[:, 0]
    o = teon_measures(Ms, s)
    assert abs(o["rE"].item() - 1) < 1e-4 and abs(o["cosW"].item() - 1) < 1e-4


def test_full_rank_s_in_both_row_spaces():
    # r < d, independent row spaces both containing s: per-layer ‖msign(M)s‖² = 1 each, joint 1 -> rE = 1/2; fs <= 1/r
    g = torch.Generator().manual_seed(2)
    r, d = 6, 40
    s = _orth(d, 1, g)[:, 0]
    Ms = []
    for _ in range(2):
        R = torch.randn(r - 1, d, generator=g)
        R = R - (R @ s)[:, None] * s[None, :]
        Ms.append((torch.randn(r, r, generator=g) @ torch.cat([s[None], R]))[None])
    o = teon_measures(Ms, s)
    assert abs(o["rE"].item() - 0.5) < 1e-3
    assert abs(o["fs_pl"].item() - 1 / r) < 1e-4
    srand = torch.nn.functional.normalize(torch.randn(d, generator=g), dim=0)
    assert o["fs_pl"].item() >= teon_measures(Ms, srand)["fs_pl"].item()


def test_whitening_matches_optimizer_order():
    # recipe: z = lowrank_isqrt(m * q, A side), W = lowrank_isqrt(msign z) * q (optim.py _cw_apply_grouped)
    from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
    g = torch.Generator().manual_seed(3)
    r, d, k = 5, 24, 4
    M = torch.randn(1, r, d, generator=g)
    D = torch.rand(d, generator=g) + 0.5
    U = _orth(d, k, g)
    K = torch.rand(k, generator=g) + 0.2
    q = D.rsqrt()
    lr = {"A": (U[None], K[None] - 1, K[None].rsqrt() - 1)}
    z_ref = LR._lowrank_isqrt(lr, "A", M * q)
    assert torch.allclose(whiten(M, (D, U, K)), z_ref, atol=1e-5)
    assert torch.allclose(unwhiten(z_ref, (D, U, K)), LR._lowrank_isqrt(lr, "A", z_ref) * q, atol=1e-5)
    assert torch.allclose(nmap(nmap(M, U, K), U, K ** -1), M, atol=1e-4)   # N(K) N(1/K) = I


def test_whiten_identity_metric_is_raw():
    g = torch.Generator().manual_seed(4)
    Ms = [torch.randn(3, 4, 16, generator=g) for _ in range(2)]
    s = torch.nn.functional.normalize(torch.randn(16, generator=g), dim=0)
    met = (torch.ones(16), None, None)
    a, b = teon_measures(Ms, s), teon_measures(Ms, s, [met, met])
    assert all(torch.allclose(a[k], b[k], atol=1e-5) for k in a)


def test_top_right_recovers_shared_direction():
    g = torch.Generator().manual_seed(5)
    s = torch.nn.functional.normalize(torch.randn(32, generator=g), dim=0)
    Ms = [torch.randn(4, generator=g)[:, None] * s[None] * 10 + 0.01 * torch.randn(4, 32, generator=g) for _ in range(2)]
    assert abs(top_right(Ms) @ s) > 0.999
