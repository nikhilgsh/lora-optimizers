"""CPU checks of scripts/diag/cross_block_fit.py: a block-diagonal truth gives cross_gain 0 for the stacked fits'
reference and KL(sep) = 0; a truth whose only cross structure is per-channel diagonal is recovered exactly by ch2; the
GQA mask pairs q head h with kv head h // n_rep; head_scores gives zero cross-head energy for a head-block truth."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "diag"))
from cross_block_fit import gqa_mask, head_scores, score_group  # noqa: E402

DT = torch.float64


def _spd(d, seed, k=3):
    g = torch.Generator().manual_seed(seed)
    V = torch.randn(d, k, generator=g, dtype=DT)
    return torch.diag(torch.rand(d, generator=g, dtype=DT) + 0.5) + V @ V.T


def test_blockdiag_truth_has_no_cross_information():
    T = torch.block_diag(_spd(6, 0), _spd(4, 1))
    nys = [(torch.diagonal(b).clone(), None, None) for b in (T[:6, :6], T[6:, 6:])]
    out = score_group(T, [6, 4], 1e-9, nys, ks=(10,), Gbar=torch.randn(10, 3, dtype=DT))
    assert abs(out["kl"]["sep"]) < 1e-9 and abs(out["kl"]["orc10"]) < 1e-9
    assert out["kl"]["sep_nys"] > 0 and out["kl"]["sep_orc"] < 1e-9 + out["kl"]["sep_nys"]
    assert out["stepm"]["sep"]["lin"] < 1e-12 and out["stepm"]["sep"]["polar_blk"] < 1e-12


def test_channel_cross_recovered_by_ch2():
    d = 5
    A, B = torch.diag(torch.rand(d, dtype=DT) + 1), torch.diag(torch.rand(d, dtype=DT) + 1)
    c = 0.5 * torch.sqrt(A.diagonal() * B.diagonal())
    T = torch.block_diag(A, B)
    T[torch.arange(d), d + torch.arange(d)] = c
    T[d + torch.arange(d), torch.arange(d)] = c
    out = score_group(T, [d, d], 1e-12, None, ks=(2,), kind="gu")
    assert out["kl"]["sep"] > 0.1
    assert abs(out["kl"]["ch2"]) < 1e-8 and out["shrink"]["ch2"] == 1.0
    assert abs(out["cross_gain"]["ch2"] - 1) < 1e-8
    assert abs(out["chan_corr_absmed"] - 0.5) < 1e-6


def test_shrink_when_cross_not_pd():
    d = 3
    T = torch.eye(2 * d, dtype=DT)
    T[:d, d:] = 0.9 * torch.ones(d, d, dtype=DT) / d + 0.05 * torch.eye(d, dtype=DT)
    T[d:, :d] = T[:d, d:].T
    T = T + 0.3 * torch.eye(2 * d, dtype=DT)
    out = score_group(T, [d, d], 1e-12, None, ks=(1,), kind="gu")
    assert 0 < out["shrink"]["ch2"] <= 1.0


def test_gqa_mask():
    m = gqa_mask([8 * 2, 2 * 2, 2 * 2], head_dim=2, n_rep=4)   # 8 q heads, 2 kv heads, head_dim 2
    assert m[0, 16] and not m[0, 18]            # q head 0 ↔ k head 0, not k head 1
    assert m[14, 18] and m[14, 22]              # q head 7 ↔ k head 1, v head 1
    assert m[16, 20] and not m[16, 22]          # k head 0 ↔ v head 0
    assert not m[0, 2]                          # q-q (within module) never in the cross mask


def test_head_scores_block_truth():
    T = torch.block_diag(*[_spd(4, s) for s in range(3)])
    out = head_scores(T, 1e-9, 4, (T.diagonal().clone(), None, None))
    assert out["cross_head_energy"] < 1e-12 and abs(out["kl_head_1scale"]) < 1e-6
    assert abs(out["closed_head"] - 1) < 1e-6


def test_lowrank_with_block_base():
    from structure_kl import lowrank
    from dside_step_err import psd_pow
    T = _spd(12, 5, k=4)
    hb = [T[i:i + 4, i:i + 4] for i in (0, 4, 8)]
    base = (torch.block_diag(*[psd_pow(b, 0.5) for b in hb]), torch.block_diag(*[psd_pow(b, -0.5) for b in hb]))
    assert torch.allclose(lowrank(T, 12, base), T, atol=1e-9)         # full rank: exact
    M0 = lowrank(T, 0, base)
    c = M0[0, 0] / T[0, 0]
    assert torch.allclose(M0, c * torch.block_diag(*hb), atol=1e-9)    # rank 0: the base up to scale
    out = head_scores(T, 1e-12, 4)
    assert out["kl_head_r256"] < 1e-8 and out["kl_head_r32"] <= out["kl_head"] + 1e-9
