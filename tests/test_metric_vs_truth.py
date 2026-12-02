"""CPU tests of scripts/diag/metric_vs_truth.py scoring on synthetic metrics with known KL."""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "diag"))
from metric_vs_truth import closed, rotate_top, used_dense  # noqa: E402
from head_tail import kl_best_scale  # noqa: E402
from structure_kl import logdet  # noqa: E402

from lora_playground.optim import LowRankCurvatureWhitenLoRA  # noqa: E402


def _kl_eig(T, S):
    """Independent: KL(N(0,T)‖N(0,cS)) at the best c, from the eigenvalues mu of S^-1/2 T S^-1/2:
    1/2 [d log(mean mu) - sum log mu]."""
    ev, V = torch.linalg.eigh(S)
    Sih = (V * ev.rsqrt()) @ V.T
    mu = torch.linalg.eigvalsh(Sih @ T @ Sih)
    return 0.5 * (len(mu) * math.log(mu.mean().item()) - mu.log().sum().item())


def _spd(d, seed, cond=50.0):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    ev = torch.logspace(0, math.log10(cond), d, dtype=torch.float64)
    return (Q * ev) @ Q.T


def test_known_kl_closed_form():
    T = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64)       # eigenvalues 3, 1
    # KL(T‖I) best scale: 1/2 [2 log(tr T / 2) - log det T] = 1/2 [2 log 2 - log 3]
    want = 0.5 * (2 * math.log(2.0) - math.log(3.0))
    assert abs(kl_best_scale(T, torch.eye(2, dtype=T.dtype), logdet(T)) - want) < 1e-12
    # diag(T) = 2I is I up to scale, so closed(I) = 0 and closed(T) = closed(5T) = 1
    assert abs(closed(T, torch.eye(2, dtype=T.dtype))) < 1e-12
    assert abs(closed(T, T) - 1.0) < 1e-12 and abs(closed(T, 5.0 * T) - 1.0) < 1e-12


def test_closed_matches_independent_eigen_kl():
    T, S = _spd(12, 0), _spd(12, 1)
    want = 1.0 - _kl_eig(T, S) / _kl_eig(T, torch.diag(T.diagonal()))
    assert abs(closed(T, S) - want) < 1e-9


def test_used_dense_matches_optimizer_gram():
    """A Q̂ Aᵀ and Bᵀ P̂ B built from used_dense equal the optimizer's diagonal Gram plus
    LowRankCurvatureWhitenLoRA._lowrank_gram (the metric the step actually applies)."""
    g = torch.Generator().manual_seed(3)
    r, d, k = 4, 16, 5
    D = torch.rand(d, generator=g, dtype=torch.float64) + 0.1
    U, _ = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))
    K = torch.rand(k, generator=g, dtype=torch.float64) * 5 + 0.05
    S = used_dense(D, U, K)
    lr = {"A": (U[None], (K - 1)[None], None), "B": (U[None], (K - 1)[None], None)}
    A = torch.randn(r, d, generator=g, dtype=torch.float64)
    want_A = (A * D) @ A.T + LowRankCurvatureWhitenLoRA._lowrank_gram(lr, "A", A[None], D[None])[0]
    assert torch.allclose(A @ S @ A.T, want_A, atol=1e-10)
    B = torch.randn(d, r, generator=g, dtype=torch.float64)
    want_B = B.T @ (D[:, None] * B) + LowRankCurvatureWhitenLoRA._lowrank_gram(lr, "B", B[None], D[None])[0]
    assert torch.allclose(B.T @ S @ B, want_B, atol=1e-10)
    # K = 1 (before the first refresh) is the diagonal metric exactly
    assert torch.allclose(used_dense(D, U, torch.ones(k, dtype=D.dtype)), torch.diag(D), atol=1e-12)


def test_closed_detects_lowrank_part():
    """A spiked truth: the diagonal-only metric scores ~0, the exact diag+rank-k metric 1."""
    g = torch.Generator().manual_seed(4)
    d, k = 20, 3
    D = torch.rand(d, generator=g, dtype=torch.float64) + 0.5
    U, _ = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))
    K = torch.tensor([30.0, 10.0, 4.0], dtype=torch.float64)
    T = used_dense(D, U, K)
    assert abs(closed(T, T) - 1.0) < 1e-10
    assert closed(T, used_dense(D, U, torch.ones(k, dtype=D.dtype))) < 0.3


def test_rotation_monotone():
    T = _spd(16, 5, cond=1e3)
    vals = [closed(T, rotate_top(T, 3, math.radians(a))) for a in (0, 2, 5, 10, 20, 45, 90)]
    assert abs(vals[0] - 1.0) < 1e-9
    assert all(x > y for x, y in zip(vals, vals[1:])), vals


def _lr_metric(d, k, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    D = (torch.rand(d, generator=g, dtype=torch.float64) + 0.2) * scale
    U, _ = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))
    U = U + 0.01 * torch.randn(d, k, generator=g, dtype=torch.float64)   # int8-like: not exactly orthonormal
    K = torch.rand(k, generator=g, dtype=torch.float64) * 8 + 0.1
    return D, U, K


def test_lowrank_kl_matches_dense():
    """frozen_metric_score.kl (Woodbury, k x k only) equals the dense best-scale KL."""
    from frozen_metric_score import diag_of, kl
    d = 24
    F, S = _lr_metric(d, 4, 10), _lr_metric(d, 3, 11, scale=3.0)
    dense = lambda M: (M[0].sqrt()[:, None] * (torch.eye(d, dtype=torch.float64)
                       + (M[1] * (M[2] - 1)) @ M[1].T) * M[0].sqrt()[None, :])
    Fd, Sd = dense(F), dense(S)
    assert abs(kl(F, S) - kl_best_scale(Fd, Sd, logdet(Fd))) < 1e-8
    assert abs(kl(F, (S[0], None, None)) - kl_best_scale(Fd, torch.diag(S[0]), logdet(Fd))) < 1e-8
    assert abs(kl(F, diag_of(F)) - kl_best_scale(Fd, torch.diag(Fd.diagonal()), logdet(Fd))) < 1e-8
    assert abs(kl(F, F)) < 1e-10 and abs(kl(F, (2 * F[0], F[1], F[2]))) < 1e-10
