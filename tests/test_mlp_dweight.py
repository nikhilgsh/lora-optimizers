"""CPU tests for scripts/diag/mlp_dweight.py: per-token accumulation, model algebra, Sinkhorn diagonal fit."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "diag"))
md = pytest.importorskip("mlp_dweight")


def _stats(seed=0, d=12, p=5, n=60, zero_masked=True):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(p, d, generator=g, dtype=torch.float64)
    A = md.new_acc("cpu", d=d, p=p)
    for k in A:
        if torch.is_tensor(A[k]):
            A[k] = A[k].double()
    toks = []
    for _ in range(3):
        phi = torch.rand(n, d, generator=g, dtype=torch.float64)
        de = torch.randn(n, p, generator=g, dtype=torch.float64)
        sup = torch.rand(n, generator=g) > 0.3
        if zero_masked:
            de[~sup] = 0
        md.accumulate(A, phi, de, W, sup)
        toks.append((phi, de, sup))
    return A, W, toks


def test_accumulate_matches_direct():
    A, W, toks = _stats(zero_masked=False)
    phi = torch.cat([t[0] for t in toks]); de = torch.cat([t[1] for t in toks]); sup = torch.cat([t[2] for t in toks])
    a = de @ W
    w = a.square().sum(1)
    assert A["n"] == phi.shape[0] and A["ns"] == int(sup.sum())
    torch.testing.assert_close(A["PPw"] / A["sw"], (phi * w[:, None]).T @ phi / w.sum())
    torch.testing.assert_close(A["PPs"], phi[sup].T @ phi[sup])
    torch.testing.assert_close(A["muw"], (phi * w[:, None]).sum(0))
    torch.testing.assert_close(A["Sds"], de[sup].T @ de[sup])
    assert abs(A["sws"] - w[sup].sum().item()) < 1e-9 * w.sum().item()


def test_models_algebra():
    A, W, toks = _stats()
    P, dg = md.build_models(A, W, torch.eye(W.shape[0], dtype=torch.float64))
    # δ = 0 on masked tokens: the 2-group mixture equals K ⊙ Φ_s, and the masked share of ‖a‖² is 0
    torch.testing.assert_close(P["mix2"], P["sup"])
    assert dg["w_masked_frac"] == 0 and abs(dg["sd_masked_frac"]) < 1e-12
    # rank-1 mean form: μμᵀ off the diagonal, diag(Φ) on it
    Phi = A["PPw"] / A["sw"]; mu = A["muw"] / A["sw"]
    R = md.rank1_mean(Phi, mu)
    off = ~torch.eye(Phi.shape[0], dtype=torch.bool)
    torch.testing.assert_close(R[off], (mu[:, None] * mu[None, :])[off])
    torch.testing.assert_close(R.diagonal(), torch.maximum(Phi.diagonal(), mu.square()))
    for nm, X in P.items():
        assert torch.linalg.eigvalsh(0.5 * (X + X.T)).min() > -1e-10 * X.diagonal().max(), nm


def test_sinkhorn_recovers_planted_diagonal():
    g = torch.Generator().manual_seed(1)
    n = 20
    B = torch.randn(n, n, generator=g, dtype=torch.float64)
    X = B @ B.T + n * torch.eye(n, dtype=torch.float64)
    d0 = torch.exp(0.5 * torch.randn(n, generator=g, dtype=torch.float64))
    T = 3.0 * d0[:, None] * X * d0[None, :]
    M, trace, at_box = md.sinkhorn_fit(T, X, iters=(1, 10, 200))
    assert trace[200] < 1e-5 and trace[200] <= trace[10] <= trace[1]
    c = (M / T).mean()
    torch.testing.assert_close(M / c, T, rtol=1e-3, atol=1e-6)
    assert at_box == 0


def test_accumulate_uu_optional():
    g = torch.Generator().manual_seed(2)
    d, p, n = 7, 3, 20
    W = torch.randn(p, d, generator=g, dtype=torch.float64)
    A = md.new_acc("cpu", d=d, p=p)
    for k in A:
        if torch.is_tensor(A[k]):
            A[k] = A[k].double()
    A["UU"] = torch.zeros(d, d, dtype=torch.float64)
    phi = torch.rand(n, d, generator=g, dtype=torch.float64)
    de = torch.randn(n, p, generator=g, dtype=torch.float64)
    du = phi * (de @ W)
    md.accumulate(A, phi, de, W, torch.ones(n, dtype=torch.bool), du)
    torch.testing.assert_close(A["UU"], du.T @ du)
