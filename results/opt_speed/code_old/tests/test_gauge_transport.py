import torch

from lora_playground import gauge_transport as gt

torch.manual_seed(0)
D = torch.float64


def _pair(r=3, din=7, dout=5, batch=()):
    return torch.randn(*batch, r, din, dtype=D), torch.randn(*batch, dout, r, dtype=D)


def _loss(A, B, W0, Y, X):
    # any smooth loss of B A
    return torch.tanh((W0 + B @ A) @ X - Y).square().sum()


def test_gradient_transport_exact_by_autograd_and_fd():
    A, B = _pair()
    W0, Y, Xin = torch.randn(5, 7, dtype=D), torch.randn(5, 4, dtype=D), torch.randn(7, 4, dtype=D)
    Xg = 0.3 * torch.randn(3, 3, dtype=D)

    def grads(A, B):
        A, B = A.clone().requires_grad_(), B.clone().requires_grad_()
        _loss(A, B, W0, Y, Xin).backward()
        return A.grad, B.grad

    gA, gB = grads(A, B)
    A2, B2 = gt.apply_gauge(A, B, Xg)
    assert torch.allclose(B2 @ A2, B @ A, atol=1e-12)
    gA2, gB2 = grads(A2, B2)
    assert torch.allclose(gt.transport_grad_A(gA, Xg), gA2, atol=1e-10)
    assert torch.allclose(gt.transport_grad_B(gB, Xg), gB2, atol=1e-10)
    # central finite difference of the loss at the new parametrization along a random direction
    E_A, E_B, h = torch.randn_like(A2), torch.randn_like(B2), 1e-6
    fd = (_loss(A2 + h * E_A, B2 + h * E_B, W0, Y, Xin) - _loss(A2 - h * E_A, B2 - h * E_B, W0, Y, Xin)) / (2 * h)
    pred = (gt.transport_grad_A(gA, Xg) * E_A).sum() + (gt.transport_grad_B(gB, Xg) * E_B).sum()
    assert abs(fd - pred) < 1e-6 * max(1.0, abs(pred))


def test_gauge_component_recovers_pure_gauge_and_projects():
    A, B = _pair(batch=(4,))
    X = 1e-3 * torch.randn(4, 3, 3, dtype=D)
    dA, dB = X @ A, -B @ X                     # first-order gauge displacement
    Xh = gt.gauge_component(A, B, dA, dB)
    assert torch.allclose(Xh, X, atol=1e-12)
    assert torch.allclose(gt.gauge_share(A, B, dA, dB, Xh), torch.ones(4, dtype=D), atol=1e-10)
    # orthogonality of the residual to the gauge tangent space (normal equations)
    dA, dB = torch.randn_like(A), torch.randn_like(B)
    Xh = gt.gauge_component(A, B, dA, dB)
    rA, rB = dA - Xh @ A, dB + B @ Xh
    Z = torch.randn(4, 3, 3, dtype=D)
    assert ((rA * (Z @ A)).sum((-2, -1)) - (rB * (B @ Z)).sum((-2, -1))).abs().max() < 1e-10
    assert (gt.gauge_share(A, B, dA, dB, Xh) < 1).all()


def test_gauge_component_zero_B():
    A = torch.randn(3, 9, dtype=D); B = torch.zeros(6, 3, dtype=D)
    dA, dB = torch.randn_like(A), torch.randn_like(B)
    Xh = gt.gauge_component(A, B, dA, dB)
    assert torch.allclose(Xh, dA @ A.T @ torch.linalg.inv(A @ A.T), atol=1e-10)


def test_cg_matches_eigh():
    A, B = _pair(r=8, din=40, dout=30, batch=(5,))
    dA, dB = torch.randn_like(A), torch.randn_like(B)
    X0 = gt.gauge_component(A, B, dA, dB)
    X1, rel = gt.solve_gauge_cg(*gt.sylvester_rhs(A, B, dA, dB), iters=200, tol=1e-12)
    assert rel.max() < 1e-10
    assert torch.allclose(X0, X1, atol=1e-8)


def test_cov_transport_consistent_with_gradient_transport():
    A, B = _pair(r=3, din=6, dout=4)
    X = 0.2 * torch.randn(3, 3, dtype=D)
    gA, gB = torch.randn_like(A), torch.randn_like(B)
    cA = gA.mT.unsqueeze(-1); CA = cA @ cA.mT
    cB = gB.unsqueeze(-1); CB = cB @ cB.mT
    tA, tB = gt.transport_grad_A(gA, X), gt.transport_grad_B(gB, X)
    assert torch.allclose(torch.diagonal(gt.transport_cov_A(CA, X), dim1=-2, dim2=-1).mT, tA * tA, atol=1e-12)
    assert torch.allclose(torch.diagonal(gt.transport_cov_B(CB, X), dim1=-2, dim2=-1), tB * tB, atol=1e-12)


def test_trackers_identity_without_gauge_and_scores_zero():
    A, B = _pair(batch=(2,))
    tr = gt.GaugeTrackers(A, B)
    for _ in range(20):
        tr.update(torch.randn_like(A), torch.randn_like(B))
        tr.transport(torch.zeros(2, 3, 3, dtype=D))
    assert torch.allclose(tr.mA_raw, tr.mA_tr) and torch.allclose(tr.vA_raw, tr.vA_tr)
    assert torch.allclose(tr.vB_raw, tr.vB_tr)
    gs = torch.randn(8, *A.shape, dtype=D)
    assert gt.mean_score(gs, tr.mA_raw, tr.mA_tr).abs().max() < 1e-12
    assert gt.second_moment_score(gs, tr.vA_raw, tr.vA_tr).abs().max() < 1e-9


def test_drift_log_windows_and_ema():
    log = gt.GaugeDriftLog(2, 3, "cpu", dtype=D, betas=(0.5,), short=2, blocks=3)
    Xs = [torch.randn(2, 3, 3, dtype=D) for _ in range(6)]
    for X in Xs:
        log.update(X)
    assert torch.allclose(log.window(), Xs[-1] + Xs[-2])
    assert torch.allclose(log.window(long=True), sum(Xs))
    ema = sum(0.5 ** (7 - u) * Xs[u - 1] for u in range(1, 7))
    assert torch.allclose(log.ema[0.5], ema)


def test_gram_transport_and_score():
    A, B = _pair(r=3, din=6, dout=4)
    X = 0.2 * torch.randn(3, 3, dtype=D)
    gA, gB = torch.randn_like(A), torch.randn_like(B)
    tA, tB = gt.transport_grad_A(gA, X), gt.transport_grad_B(gB, X)
    assert torch.allclose(gt.transport_gram_A(gA @ gA.T, X), tA @ tA.T, atol=1e-12)
    assert torch.allclose(gt.transport_gram_B(gB.T @ gB, X), tB.T @ tB, atol=1e-12)
    C = torch.eye(3, dtype=D) * 2.0
    want = 6 * 3 * torch.log(torch.tensor(2.0, dtype=D)) + (gA * gA).sum() / 2
    assert torch.allclose(gt.gram_score(C, gA, "A"), want)
    # proper: the true covariance scores better in expectation than a perturbed one
    Ctrue = torch.tensor([[2.0, 0.5, 0], [0.5, 1.0, 0], [0, 0, 0.5]], dtype=D)
    Lc = torch.linalg.cholesky(Ctrue)
    G = Lc @ torch.randn(4000, 3, 50, dtype=D)
    assert gt.gram_score(Ctrue, G, "A").mean() < gt.gram_score(Ctrue + 0.3 * torch.eye(3, dtype=D), G, "A").mean()


def test_train_recorder_matches_reference_trackers():
    torch.manual_seed(1)
    r, P = 3, 2
    shapes = [(8, 5), (6, 9)]                    # (d_in, d_out) per pair
    pairs = [(torch.nn.Parameter(torch.randn(r, di)), torch.nn.Parameter(0.5 * torch.randn(do, r))) for di, do in shapes]
    rec = gt.TrainGaugeRecorder(P, r, "cpu", cg_iters=500, cg_tol=1e-7)
    refs = [gt.GaugeTrackers(A.data.double(), B.data.double()) for A, B in pairs]
    for step in range(1, 26):
        for A, B in pairs:
            A.grad, B.grad = torch.randn_like(A), torch.randn_like(B)
        rec.pre(pairs)
        pre = [(A.data.double().clone(), B.data.double().clone()) for A, B in pairs]
        for (A, B), ref in zip(pairs, refs):
            ref.update(A.grad.double(), B.grad.double())
        with torch.no_grad():
            for A, B in pairs:                   # optimizer-like step plus a gauge rotation
                A.add_(-0.05 * A.grad); B.add_(-0.05 * B.grad)
                Xg = 0.02 * torch.randn(r, r)
                A2, B2 = gt.apply_gauge(A.data, B.data, Xg); A.copy_(A2); B.copy_(B2)
        rec.post(pairs, step)
        for (A, B), (A0, B0), ref in zip(pairs, pre, refs):
            ref.transport(gt.gauge_component(A0, B0, A.data.double() - A0, B.data.double() - B0))
    for i, ref in enumerate(refs):
        assert torch.allclose(rec.state["mA_tr"][i].double(), ref.mA_tr, rtol=1e-3, atol=1e-4)
        assert torch.allclose(rec.state["mB_tr"][i].double(), ref.mB_tr, rtol=1e-3, atol=1e-4)
        assert torch.allclose(rec.state["mA_raw"][i].double(), ref.mA_raw, atol=1e-5)
        assert torch.allclose(rec.state["GA_tr"][i].double(), ref.GA_tr, rtol=1e-3, atol=1e-4)
        assert torch.allclose(rec.state["GB_tr"][i].double(), ref.GB_tr, rtol=1e-3, atol=1e-4)
    assert rec.rows[-1]["cg_rel"].max() < 1e-5

    def fresh():
        for A, B in pairs:
            A.grad, B.grad = torch.randn_like(A), torch.randn_like(B)
    out = rec.score(pairs, fresh, K=4)
    assert out["score_D_m"].shape == (P,) and len(out["score_D_m_per_draw"]) == 4
    assert (out["score_fe_m"] > 0).all()


def test_cg_zero_rhs_float32():
    A = torch.randn(2, 3, 9); B = torch.zeros(2, 6, 3)
    X, rel = gt.solve_gauge_cg(*gt.sylvester_rhs(A, B, torch.zeros_like(A), torch.randn_like(B)))
    assert torch.isfinite(X).all() and (X == 0).all() and (rel == 0).all()


def test_gram_score_rank_deficient_fp32_tracker():
    """Regression: an EMA Gram tracker built from fewer (low-rank) gradients than r, in fp32, is numerically
    indefinite; the previous 1e-6 * mean-diag fp32 damping failed Cholesky (crashed the r256 real-run score)."""
    g = torch.Generator().manual_seed(0)
    r = 256
    gs = [torch.randn(r, 4, generator=g) * torch.logspace(0, -4, 4) for _ in range(20)]
    C = (sum(x @ x.T for x in gs) / 20).float().unsqueeze(0)
    old = C + 1e-6 * torch.diagonal(C, dim1=-2, dim2=-1).mean(-1)[:, None, None] * torch.eye(r)
    assert int(torch.linalg.cholesky_ex(old).info) > 0          # the old recipe fails on this input
    Gf = torch.randn(1, r, 10, generator=g)
    S = Gf @ Gf.mT
    s_new = gt.gram_score_from_outer(gt.ridge_gram(C, 1e-3), S, 10)
    assert torch.isfinite(s_new).all()
    # fallback path (no ridge, Cholesky fails) is finite too
    assert torch.isfinite(gt.gram_score_from_outer(old, S, 10)).all()
    # raw and transported get the identical ridge: with X = 0 they score identically
    assert torch.allclose(gt.gram_score(gt.ridge_gram(C), Gf, "A"), gt.gram_score(gt.ridge_gram(C.clone()), Gf, "A"))


def test_recorder_saves_before_and_during(tmp_path):
    r = 3
    pairs = [(torch.nn.Parameter(torch.randn(r, 6)), torch.nn.Parameter(0.5 * torch.randn(5, r)))]
    rec = gt.TrainGaugeRecorder(1, r, "cpu")
    path = tmp_path / "g.npz"
    rec.autosave(str(path), ["p0"], every=2)
    for step in range(1, 5):
        for A, B in pairs:
            A.grad, B.grad = torch.randn_like(A), torch.randn_like(B)
        rec.pre(pairs)
        with torch.no_grad():
            for A, B in pairs:
                A.add_(-0.05 * A.grad); B.add_(-0.05 * B.grad)
        rec.post(pairs, step)
        if step == 2:
            import numpy as np
            assert np.load(path)["xF"].shape == (2, 1)
