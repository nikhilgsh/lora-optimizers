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


def test_side_direction_matches_d_only_and_dense_diag():
    from lora_playground.cond_decomp import kfac_tilde, side_direction, sym_pow
    from lora_playground.third_party.dimuon import _conditioner
    g = torch.Generator().manual_seed(5)
    MA, MB = torch.randn(4, 30, generator=g), torch.randn(30, 4, generator=g)
    MA[:, :2] *= 20.0
    MB[:3] *= 20.0
    R = _conditioner(MA.unsqueeze(0), -2, 1e-4)[0]
    L = _conditioner(MB.unsqueeze(0), -1, 1e-4)[0]
    assert torch.allclose(side_direction(MA, "A", R, R), factor_direction(MA, "d_only", "A"), atol=1e-5)
    assert torch.allclose(side_direction(MB, "B", L, L), factor_direction(MB, "d_only", "B"), atol=1e-5)
    # dense operator that is diagonal == the vector form; sym_pow inverts
    X = torch.randn(200, 30, generator=g, dtype=torch.float64)
    S = kfac_tilde(X.T @ X)
    assert math.isclose(torch.linalg.eigvalsh(S).mean().item(), 1 + 1e-4, rel_tol=1e-9)
    lam, V = torch.linalg.eigh(S)
    assert torch.allclose(sym_pow(lam, V, -0.5) @ sym_pow(lam, V, -0.5) @ S, torch.eye(30, dtype=torch.float64), atol=1e-8)
    Sd = torch.diag(S.diagonal()).float()
    p = S.diagonal().float() ** -0.25
    assert torch.allclose(side_direction(MA, "A", p, p), side_direction(MA, "A", torch.diag(p), torch.diag(p)), atol=1e-5)
    assert torch.allclose(side_direction(MB, "B", p, p), side_direction(MB, "B", torch.diag(p), torch.diag(p)), atol=1e-5)
    del Sd


def test_r_side_direction():
    from lora_playground.cond_decomp import RSIDE, r_side_direction, r_side_ops
    g = torch.Generator().manual_seed(6)
    A, B = torch.randn(4, 30, generator=g), torch.randn(30, 4, generator=g) * 3.0
    MA, MB = torch.randn(4, 30, generator=g), torch.randn(30, 4, generator=g)
    MA[:, :2] *= 20.0
    MB[:3] *= 20.0
    one = torch.tensor(1.0)
    assert torch.allclose(r_side_direction(MA, "A", one), factor_direction(MA, "d_only", "A"), atol=1e-5)
    assert torch.allclose(r_side_direction(MB, "B", one), factor_direction(MB, "d_only", "B"), atol=1e-5)
    # r_dimuon then per-factor renormalised == dimuon
    PA, PB = r_side_ops("r_dimuon", A, B, MA, MB)
    assert torch.allclose(r_side_direction(MA, "A", PA), factor_direction(MA, "dimuon", "A"), atol=1e-5)
    assert torch.allclose(r_side_direction(MB, "B", PB), factor_direction(MB, "dimuon", "B"), atol=1e-5)
    # a per-factor scalar is a no-op (scale-invariant polar inside, per-factor renormalisation outside)
    sA, _ = r_side_ops("r_scalar", A, B, MA, MB)
    assert torch.allclose(r_side_direction(MA, "A", sA), factor_direction(MA, "d_only", "A"), atol=1e-5)
    # dense gram with a diagonal Gram == colnorm (B with orthogonal columns)
    Q, _ = torch.linalg.qr(torch.randn(30, 4, generator=g))
    Bo = Q * torch.tensor([1.0, 2.0, 3.0, 4.0])
    gA, _ = r_side_ops("r_gram", A, Bo, MA, MB)
    cA, _ = r_side_ops("r_colnorm", A, Bo, MA, MB)
    assert torch.allclose(gA, torch.diag(cA), atol=1e-4)
    assert torch.allclose(r_side_direction(MA, "A", gA), r_side_direction(MA, "A", cA), atol=1e-4)
    for k in RSIDE:
        PA, PB = r_side_ops(k, A, B, MA, MB)
        assert torch.isfinite(r_side_direction(MA, "A", PA, M_inner=torch.randn(4, 30, generator=g))).all()
        assert torch.isfinite(r_side_direction(MB, "B", PB)).all()


def test_snr_per_coord():
    from lora_playground.cond_decomp import snr_per_coord
    g = torch.Generator().manual_seed(7)
    K, r, d = 4000, 3, 5
    mu = torch.zeros(r, d)
    mu[:, 0] = torch.tensor([1.0, 2.0, 2.0])      # ||μ||² = 9 on coordinate 0, zero elsewhere
    sd = torch.tensor([1.0, 1.0, 2.0, 1.0, 1.0])  # per-entry noise sd per coordinate
    Gs = mu + torch.randn(K, r, d, generator=g) * sd
    s = snr_per_coord(Gs, "A")
    assert abs(s[0].item() - 9 / 3) < 0.15 and (s[1:] < 0.02).all()
    # B orientation and a rotation: rotated coordinates give the rotated answer
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    sB = snr_per_coord(Q @ Gs.transpose(1, 2), "B", Q)   # Qᵀ (Q Gsᵀ) = Gsᵀ: original coordinates
    assert torch.allclose(sB, s, atol=1e-4)


def test_gram_stats_matches_direct():
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_file_location("summ", "scripts/diag/dimuon_cond_onestep_summary.py")
    summ = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summ)
    rng = np.random.default_rng(0)
    K, nb, dim = 6, 5, 20
    X = rng.normal(size=(K, dim)) + 2.0
    Hm = rng.normal(size=(dim, dim))
    Hm = Hm @ Hm.T
    gb = rng.normal(size=(nb, dim))
    row = dict(E=(X @ X.T).tolist(), H=(X @ Hm @ X.T).tolist(), Gb=(gb @ X.T).tolist())
    w = rng.multinomial(K, np.ones(K) / K).astype(float)
    u = rng.multinomial(nb, np.ones(nb) / nb).astype(float)
    r = summ.gram_stats(row, w, u, B=64)
    m = (w[:, None] * X).sum(0) / K
    xi = X - m
    hn = (w * np.einsum("ki,ij,kj->k", xi, Hm, xi)).sum() / (K - 1)
    hs = m @ Hm @ m - hn / K
    g1 = ((u[:, None] * gb).sum(0) / nb) @ m
    assert np.isclose(r["g1"], g1) and np.isclose(r["h_noise"], hn) and np.isclose(r["h_sig"], hs)
    assert np.isclose(r["dL"], g1 ** 2 / (2 * (hs + hn * 16 / 64)))


def test_kl_fit_recovers_kronecker():
    from lora_playground.cond_decomp import kl_fit
    g = torch.Generator().manual_seed(8)
    d_out, d_in, N = 6, 5, 4000
    Lp = torch.randn(d_out, d_out, generator=g) * 0.3 + torch.eye(d_out)
    Lq = torch.randn(d_in, d_in, generator=g) * 0.3 + torch.eye(d_in)
    P0, Q0 = Lp @ Lp.T, Lq @ Lq.T
    Gs = Lp @ torch.randn(N, d_out, d_in, generator=g) @ Lq.T        # vec G ~ N(0, Q0 ⊗ P0)
    P, Q, rel = kl_fit(Gs, diag=False, iters=20, delta=0.0)
    nP, nQ = P / P.trace(), Q / Q.trace()
    assert torch.allclose(nP, P0 / P0.trace(), atol=0.02) and torch.allclose(nQ, Q0 / Q0.trace(), atol=0.02)
    assert rel < 1e-3
    p, q, _ = kl_fit(Gs, diag=True, iters=20, delta=0.0)
    assert p.shape == (d_out,) and q.shape == (d_in,) and (p > 0).all()


def test_two_side_direction_reduces():
    from lora_playground.cond_decomp import side_direction, two_side_direction
    g = torch.Generator().manual_seed(9)
    MA, MB = torch.randn(4, 30, generator=g), torch.randn(30, 4, generator=g)
    pd = torch.rand(30, generator=g) + 0.5
    one = torch.ones(4)
    assert torch.allclose(two_side_direction(MA, "A", one, pd), side_direction(MA, "A", pd, pd), atol=1e-5)
    assert torch.allclose(two_side_direction(MB, "B", one, pd), side_direction(MB, "B", pd, pd), atol=1e-5)
    Cr = torch.randn(4, 4, generator=g)
    Cr = Cr @ Cr.T + torch.eye(4)
    D = two_side_direction(MA, "A", Cr, pd)
    assert torch.isfinite(D).all() and abs(D.norm().item() - 1) < 1e-5
