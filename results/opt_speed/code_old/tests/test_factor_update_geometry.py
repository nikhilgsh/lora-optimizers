"""optim_diagnostics.factor_update_geometry: stable rank, balance residual, weak-mode update share."""
import torch

from lora_playground.optim_diagnostics import factor_diagnostics, factor_update_geometry


def test_matches_factor_diagnostics_and_weak_share_extremes():
    g = torch.Generator().manual_seed(0)
    r, d_in, d_out = 6, 20, 15
    A0 = torch.randn(r, d_in, generator=g) * torch.linspace(0.1, 3.0, r)[:, None]
    B0 = torch.randn(d_out, r, generator=g)
    ref = factor_diagnostics(A0, B0)
    # step confined to A's top-r/2 left singular modes (zero weak share), B step in B's bottom modes (share 1)
    U, _, _ = torch.linalg.svd(A0, full_matrices=False)
    _, _, Vh = torch.linalg.svd(B0, full_matrices=False)
    dB = torch.randn(d_out, r // 2, generator=g) @ Vh[r // 2:]                # bottom right singular vectors
    dA = U[:, : r // 2] @ torch.randn(r // 2, d_in, generator=g)              # top r/2 modes
    rec = factor_update_geometry([(A0 + dA, B0 + dB)], [(A0, B0)])[0]
    for k in ("stable_rank_A", "stable_rank_B", "balance_resid"):
        assert abs(rec[k] - ref[k]) < 1e-4 * max(1.0, abs(ref[k])), (k, rec[k], ref[k])
    assert rec["weak_share_A"] < 1e-8
    assert abs(rec["weak_share_B"] - 1.0) < 1e-6


def test_zero_b_gives_nan_not_crash():
    A0 = torch.randn(4, 9)
    B0 = torch.zeros(7, 4)
    rec = factor_update_geometry([(A0 + 0.1, B0 + 0.1)], [(A0, B0)])[0]
    assert rec["stable_rank_B"] != rec["stable_rank_B"] and rec["weak_share_B"] != rec["weak_share_B"]
    assert 0.0 <= rec["weak_share_A"] <= 1.0
