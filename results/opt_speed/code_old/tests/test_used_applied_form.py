"""metric_vs_truth.applied_form: the metric the Nystrom step realizes, X^-2 with X = I + U(K^-1/2 - 1)Uᵀ (CPU)."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "diag"))
from metric_vs_truth import applied_form, used_dense  # noqa: E402


def _X(U, K):
    U, K = U.double(), K.double()
    return torch.eye(U.shape[0], dtype=torch.float64) + (U * (K.rsqrt() - 1)) @ U.T


def test_orthonormal_U_reproduces_used_dense():
    g = torch.Generator().manual_seed(0)
    U, _ = torch.linalg.qr(torch.randn(40, 12, generator=g, dtype=torch.float64))
    K = torch.rand(12, generator=g, dtype=torch.float64) * 5 + 0.05
    D = torch.rand(40, generator=g, dtype=torch.float64) + 0.5
    U2, K2 = applied_form(U.float(), K.float())
    a, b = used_dense(D, U, K), used_dense(D, U2.double(), K2.double())
    assert ((a - b).norm() / a.norm()).item() < 1e-5


def test_perturbed_U_tiny_K_is_pd_and_matches_operator():
    g = torch.Generator().manual_seed(1)
    U, _ = torch.linalg.qr(torch.randn(32, 16, generator=g, dtype=torch.float64))
    U = U + 2e-3 * torch.randn(32, 16, generator=g, dtype=torch.float64)        # int8-compression-sized error
    K = torch.full((16,), 0.5, dtype=torch.float64)
    K[:5] = 1e-8                                                                  # the refresh's clamp
    naive = torch.eye(32, dtype=torch.float64) + (U * (K - 1)) @ U.T
    assert torch.linalg.eigvalsh(naive).min() < 0                                 # the failure being fixed
    U2, K2 = applied_form(U.float(), K.float())
    M = used_dense(torch.ones(32, dtype=torch.float64), U2.double(), K2.double())
    assert torch.linalg.eigvalsh(M).min() > 0
    Xm2 = torch.linalg.matrix_power(torch.linalg.inv(_X(U, K)), 2)
    assert ((M - Xm2).norm() / Xm2.norm()).item() < 1e-4
