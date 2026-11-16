"""CPU checks for lora_playground/cond_decomp.py on a tiny linear softmax model."""
import math

import torch

from lora_playground.cond_decomp import (DIRECTIONS, bilinear, factor_direction, first_order, gn_terms, merged_inner,
                                         outlier_index, split_outlier)
from lora_playground.third_party.dimuon import Dimuon


def _toy(seed=0, d_in=12, d_out=9, r=3, n=20):
    g = torch.Generator().manual_seed(seed)
    W0 = torch.randn(d_out, d_in, generator=g, dtype=torch.float64) * 0.3
    A = torch.randn(r, d_in, generator=g, dtype=torch.float64) * 0.4
    B = torch.randn(d_out, r, generator=g, dtype=torch.float64) * 0.4
    X = torch.randn(n, d_in, generator=g, dtype=torch.float64)
    y = torch.randint(0, d_out, (n,), generator=g)
    dA = torch.randn(r, d_in, generator=g, dtype=torch.float64)
    dB = torch.randn(d_out, r, generator=g, dtype=torch.float64)
    return W0, A, B, X, y, dA, dB, 0.7


def _loss(W0, A, B, X, y, s):
    return torch.nn.functional.cross_entropy(X @ (W0 + s * B @ A).T, y)


def test_gn_terms_match_bruteforce_and_quadratic_model():
    W0, A, B, X, y, dA, dB, s = _toy()
    n = X.shape[0]
    f = lambda A_, B_: X @ (W0 + s * B_ @ A_).T
    lg, dz = torch.func.jvp(f, (A, B), (dA, dB))
    h = gn_terms(lg, dz).item() / n
    # brute force: J_W of logits is linear in W; H_W = (1/n) sum_x (x xᵀ) ⊗ (diag p - p pᵀ)
    p = torch.softmax(lg, -1)
    Delta = s * (B @ dA + dB @ A)
    brute = sum(((Delta @ X[i]) @ ((torch.diag(p[i]) - torch.outer(p[i], p[i])) @ (Delta @ X[i]))).item()
                for i in range(n)) / n
    assert math.isclose(h, brute, rel_tol=1e-6)   # gn_terms works in float32
    # logits linear in W: Hessian of L(W) is exactly GN, so d²L/dt² along the factor path at 0 equals h + 2b
    gW = torch.func.grad(lambda W: torch.nn.functional.cross_entropy(X @ W.T, y))(W0 + s * B @ A)
    gA, gB = torch.func.grad(lambda A_, B_: _loss(W0, A_, B_, X, y, s), argnums=(0, 1))(A, B)
    g1 = first_order(gA, gB, dA, dB)
    assert math.isclose(g1, (gW * Delta).sum().item(), rel_tol=1e-10)
    b = bilinear(gW, s, dA, dB)
    L = lambda t: _loss(W0, A - t * dA, B - t * dB, X, y, s).item()
    eps = 1e-4
    d1 = (L(eps) - L(-eps)) / (2 * eps)
    d2 = (L(eps) - 2 * L(0.0) + L(-eps)) / eps ** 2
    assert math.isclose(-d1, g1, rel_tol=1e-6)
    assert math.isclose(d2, h + 2 * b, rel_tol=1e-4)
    # merged norm from Grams
    assert math.isclose(merged_inner(A, B, s, dA, dB, dA, dB), (Delta ** 2).sum().item(), rel_tol=1e-10)


def test_outlier_split_terms_add_up():
    W0, A, B, X, y, dA, dB, s = _toy(1)
    iA, iB = outlier_index(dA, "A", 0.2), outlier_index(dB, "B", 0.2)
    oA, bA = split_outlier(dA, iA, "A")
    oB, bB = split_outlier(dB, iB, "B")
    assert torch.equal(oA + bA, dA) and torch.equal(oB + bB, dB)
    assert (oA[:, iA] == dA[:, iA]).all() and (oB[iB] == dB[iB]).all()
    f = lambda A_, B_: X @ (W0 + s * B_ @ A_).T
    lg, dzo = torch.func.jvp(f, (A, B), (oA, oB))
    _, dzb = torch.func.jvp(f, (A, B), (bA, bB))
    _, dz = torch.func.jvp(f, (A, B), (dA, dB))
    hoo, hbb, hob = gn_terms(lg, dzo, dzb)
    assert math.isclose((hoo + hbb + 2 * hob).item(), gn_terms(lg, dz).item(), rel_tol=1e-6)
    n_full = merged_inner(A, B, s, dA, dB, dA, dB)
    parts = merged_inner(A, B, s, oA, oB, oA, oB) + merged_inner(A, B, s, bA, bB, bA, bB) \
        + 2 * merged_inner(A, B, s, oA, oB, bA, bB)
    assert math.isclose(n_full, parts, rel_tol=1e-10)


def test_dimuon_direction_matches_vendored_step():
    """With a zero gradient, the vendored Dimuon step is -target * dimuon(M_old)/||.||."""
    g = torch.Generator().manual_seed(3)
    for shape, side in (((4, 40), "A"), ((40, 4), "B")):
        M = torch.randn(*shape, generator=g)
        M[:, 0 if side == "A" else 0] *= 1.0
        if side == "A":
            M[:, :2] *= 30.0          # outlier columns so the conditioner matters
        else:
            M[:2, :] *= 30.0
        p = torch.nn.Parameter(torch.zeros(*shape))
        opt = Dimuon([p], lr=1.0, beta1=0.9, precision="fp32", momentum_dtype=torch.float32)
        opt.state[p]["momentum"] = M.clone()
        p.grad = torch.zeros_like(p)
        opt.step()
        ref = -p.detach() / p.detach().norm()
        ours = factor_direction(M, "dimuon", side)
        assert torch.allclose(ours, ref, atol=1e-5)
        muon = factor_direction(M, "muon", side)
        assert not torch.allclose(muon, ours, atol=1e-3)
        for k in DIRECTIONS:
            assert math.isclose(factor_direction(M, k, side).norm().item(), 1.0, rel_tol=1e-5)
    # side-resolved variants: d_only == R_only on A and == L_only on B
    MA, MB = torch.randn(4, 40, generator=g), torch.randn(40, 4, generator=g)
    assert torch.equal(factor_direction(MA, "d_only", "A"), factor_direction(MA, "R_only", "A"))
    assert torch.equal(factor_direction(MB, "d_only", "B"), factor_direction(MB, "L_only", "B"))
    assert torch.equal(factor_direction(MA, "r_only", "A"), factor_direction(MA, "L_only", "A"))


def test_dimuon_direction_with_fresh_gradient_matches_vendored_step():
    """Conditioners from the old momentum, polar of the conditioned new momentum beta M + (1 - beta) g."""
    g = torch.Generator().manual_seed(4)
    for shape, side in (((4, 40), "A"), ((40, 4), "B")):
        M = torch.randn(*shape, generator=g)
        if side == "A":
            M[:, :2] *= 30.0
        else:
            M[:2, :] *= 30.0
        grad = torch.randn(*shape, generator=g) * 5.0
        p = torch.nn.Parameter(torch.zeros(*shape))
        opt = Dimuon([p], lr=1.0, beta1=0.9, precision="fp32", momentum_dtype=torch.float32)
        opt.state[p]["momentum"] = M.clone()
        p.grad = grad.clone()
        opt.step()
        ref = -p.detach() / p.detach().norm()
        ours = factor_direction(M, "dimuon", side, M_inner=0.9 * M + 0.1 * grad)
        assert torch.allclose(ours, ref, atol=1e-5)
        assert not torch.allclose(ours, factor_direction(0.9 * M + 0.1 * grad, "dimuon", side), atol=1e-4)
