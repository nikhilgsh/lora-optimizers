"""CPU tests of scripts/diag/head_input_subspace.py scoring on constructed per-head second moments."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "diag"))
from head_input_subspace import score_module, verdict  # noqa: E402


def _orth(n, k, g):
    return torch.linalg.qr(torch.randn(n, k, generator=g, dtype=torch.float64))[0]


def _Q(U, lam, floor, d):
    return (U * lam) @ U.T + floor * torch.eye(d, dtype=torch.float64)


def _stack(bases, d, floor=1e-4):
    lam = torch.linspace(10, 1, bases[0].shape[1], dtype=torch.float64)
    return torch.stack([_Q(U, lam, floor, d) for U in bases])


def test_shared_subspace_reads_shared():
    g = torch.Generator().manual_seed(0)
    d, H, r = 128, 4, 32
    U = _orth(d, 16, g)
    Q = _stack([U] * H, d)
    A = torch.cat([U.T, _orth(d, r - 16, g).T])          # span(A) contains the shared subspace
    row = score_module(Q, Q.clone(), Q.clone(), A, r)
    assert abs(row["rho_8"] - 1) < 1e-9 and abs(row["split_16"] - 1) < 1e-9
    assert abs(row["erank_ratio"] - 1) < 1e-6
    assert row["capA"] > 0.99 and abs(row["own32"] - row["capA"]) < 1e-2
    assert verdict(row) == "shared"


def test_disjoint_heads_read_bottleneck():
    g = torch.Generator().manual_seed(1)
    d, H, r = 256, 8, 32
    Ufull = _orth(d, H * 16, g)
    bases = [Ufull[:, 16 * h:16 * (h + 1)] for h in range(H)]
    Q = _stack(bases, d)
    A = Ufull[:, :r].T                                    # covers only heads 0 and 1
    row = score_module(Q, Q.clone(), Q.clone(), A, r)
    assert row["cross_16"] < 1e-6 and row["rho_16"] < 1e-6
    assert row["erank_ratio"] > 3
    assert abs(row["capA"] - 2 / H) < 1e-2 and row["own32"] > 0.99
    assert abs(row["rand_16"] - 16 / d) < 1e-12
    assert verdict(row) == "bottleneck"


def test_ustat_batched_matches_per_head():
    from dside_kl_fit import ustat_T
    g = torch.Generator().manual_seed(2)
    Gs = torch.randn(6, 3, 4, 10, generator=g, dtype=torch.float64)    # 6 microbatches, 3 heads, 4 x 10
    Hs, S = torch.einsum("mhij,mhik->hjk", Gs, Gs), Gs.sum(0)
    T = ustat_T(Hs, S, 6, 2, 1)
    for h in range(3):
        assert torch.allclose(T[h], ustat_T(Hs[h], S[h], 6, 2, 1))
