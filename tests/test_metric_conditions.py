"""lora_playground.metric_conditions on a tiny exact problem (known T, many sampled updates; fp64 reference): the
derivation's identities, each condition's estimator against its exact value, and the block updates. CPU."""
import math

import pytest
import torch

from lora_playground import metric_conditions as mc
from lora_playground.warm_sketch import mm_diag_multiplier

D_, K_, R_ = 20, 4, 5
DT = torch.float64


def _problem(seed=0):
    g = torch.Generator().manual_seed(seed)
    V = torch.linalg.qr(torch.randn(D_, D_, generator=g, dtype=DT)).Q
    lam = torch.cat([torch.tensor([30.0, 14.0, 8.0, 5.0], dtype=DT), 0.3 + 1.5 * torch.rand(D_ - 4, generator=g, dtype=DT)])
    sc = torch.exp(0.6 * torch.randn(D_, generator=g, dtype=DT))
    T = sc[:, None] * (V * lam) @ V.T * sc[None, :]                      # the per-update population E[ZᵀZ], raw coords
    Dg = T.diagonal() * torch.exp(0.3 * torch.randn(D_, generator=g, dtype=DT))      # a diagonal that is NOT optimal
    return T, Dg, g


def _target(T, Dg, s0=0.8, dl=0.05):
    """A = D^-1/2 (s0 T + δ' I) D^-1/2 = s0 C* + diag(e)."""
    w = Dg.rsqrt()
    return s0 * T * w[:, None] * w[None, :] + torch.diag(dl / Dg), dl / Dg


def _sample(T, Dg, m, g, shared=True):
    """m updates of r rows, whitened by D; `shared`: one random scale per update (rows of an update are dependent,
    E g² = 1, heavy-tailed), which a rows-are-independent estimator would get wrong."""
    torch.manual_seed(1)                                                 # the Gamma sampler reads the global RNG
    Lc = torch.linalg.cholesky(T)
    Z = torch.randn(m, R_, D_, generator=g, dtype=DT) @ Lc.T / math.sqrt(R_)
    if shared:
        gs = torch.distributions.Gamma(2.0, 2.0).sample((m,)).to(DT)     # mean 1
        Z = Z * gs.sqrt().view(m, 1, 1)
    return Z * Dg.rsqrt()


def _point(g):
    U = torch.linalg.qr(torch.randn(D_, K_, generator=g, dtype=DT)).Q
    W = mc.sym(torch.randn(K_, K_, generator=g, dtype=DT)) * 0.02 - 0.03 * torch.eye(K_, dtype=DT)
    return 0.6, U, W


def test_ls_form_and_cosine_agree_on_a_cone_and_gradients_match_finite_differences():
    T, Dg, g = _problem()
    A, _ = _target(T, Dg)
    w0, U, W = _point(g)
    ex = mc.exact_terms(A, w0, U, W)
    # min over the scale of L is d (1 - (1 - J)²), at s = f / q
    s = ex["f"] / ex["q"]
    Ls = mc.exact_terms(A, s * w0, U, s * W)["L"]
    assert Ls.item() == pytest.approx(D_ * (1 - (1 - ex["J"].item()) ** 2), rel=1e-12)
    assert Ls < ex["L"]
    L = lambda **kw: mc.exact_terms(kw.get("A", A), kw.get("w0", w0), kw.get("U", U), kw.get("W", W))["L"].item()
    h = 1e-6
    # level: dL/dw0 = -2 tr E;   weights: dL/dW = -2 UᵀEU
    assert (L(w0=w0 + h) - L(w0=w0 - h)) / (2 * h) == pytest.approx(-2 * ex["level"].item(), rel=1e-6)
    dW = mc.sym(torch.randn(K_, K_, generator=g, dtype=DT))
    assert (L(W=W + h * dW) - L(W=W - h * dW)) / (2 * h) == pytest.approx(-2 * (dW * ex["weights"]).sum().item(), rel=1e-6)
    # diagonal: dL/dlog D_j = 2 (a_j - b_j)   (A depends on D; Y is held fixed)
    dl = torch.randn(D_, generator=g, dtype=DT)
    Ap = lambda t: (lambda w: A * w[:, None] * w[None, :])(torch.exp(-0.5 * t * dl))
    assert (L(A=Ap(h)) - L(A=Ap(-h))) / (2 * h) == pytest.approx(2 * (dl * (ex["a"] - ex["b"])).sum().item(), rel=1e-6)
    # basis: dL = -4 tr(Bᵀ (I - UUᵀ) E U W) along U(t) = orth(U + t (I - UUᵀ) B)
    B = torch.randn(D_, K_, generator=g, dtype=DT)
    B = B - U @ (U.T @ B)
    Ut = lambda t: torch.linalg.qr(U + t * B).Q * torch.sign(torch.linalg.qr(U + t * B).R.diagonal())
    assert (L(U=Ut(h)) - L(U=Ut(-h))) / (2 * h) == pytest.approx(-4 * (B * ex["basis"]).sum().item(), rel=1e-5)


def test_estimated_residuals_match_the_exact_ones_and_vanish_at_the_block_optimum():
    T, Dg, g = _problem()
    A, e = _target(T, Dg)
    Z = _sample(T, Dg, 40000, g)
    ws = mc.WindowStats(Z, s0=0.8, e=e)
    w0, U, W = _point(g)
    ex, es = mc.exact_terms(A, w0, U, W), ws.terms(w0, U, W)
    rel = lambda x, y: ((x - y).norm() / y.norm()).item()
    assert rel(es["level"], ex["level"]) < 0.06 and rel(es["weights"], ex["weights"]) < 0.06
    assert rel(es["a"] - es["b"], ex["a"] - ex["b"]) < 0.08 and rel(es["basis"], ex["basis"]) < 0.08
    assert es["J"].item() == pytest.approx(ex["J"].item(), abs=3e-3)
    # the same-update products are what the estimator leaves out: the plug-in Ĉ Y Ĉ is off by far more
    Ah = ws.a_hat()
    plug = mc._pieces(Ah, Ah @ mc.y_dense(w0, U, W) @ Ah, mc.y_dense(w0, U, W), w0, U, W)
    assert rel(plug["level"], ex["level"]) < 0.06       # 40000 updates: the plug-in is fine here ...
    ws_small = mc.WindowStats(Z[:60], s0=0.8, e=e)      # ... and not with 20 (averaged over disjoint windows)
    lv, lp = [], []
    for i in range(0, 40000, 20):
        wi = mc.WindowStats(Z[i:i + 20], s0=0.8, e=e)
        Ai = wi.a_hat()
        lv.append(wi.terms(w0, U, W)["level"])
        lp.append(mc._pieces(Ai, Ai @ mc.y_dense(w0, U, W) @ Ai, mc.y_dense(w0, U, W), w0, U, W)["level"])
    lv, lp = torch.stack(lv), torch.stack(lp)
    se = lv.std() / math.sqrt(len(lv))
    assert abs(lv.mean() - ex["level"]) < 4 * se                          # unbiased at m = 20
    assert abs(lp.mean() - ex["level"]) > 6 * lp.std() / math.sqrt(len(lp))   # the plug-in is not
    assert ws_small.c2 > 0
    # level + per-direction weights: the (k + 1) system zeroes tr E and diag(UᵀEU) exactly on A ...
    w0s, wv = mc.solve_weights(mc.exact_frame(A, U))
    opt = mc.exact_terms(A, w0s, U, wv)
    assert abs(opt["level"]) < 1e-9 and opt["weights"].diagonal().abs().max() < 1e-9
    assert opt["f"].item() == pytest.approx(opt["q"].item(), rel=1e-10)    # the scale condition
    # ... the estimated residuals at that point are zero within sampling error, and the estimated solve agrees
    eo = ws.terms(w0s, U, wv)
    assert abs(eo["level"]) < 0.06 * ex["level"].abs() and eo["weights"].diagonal().abs().max() < 0.06 * ex["weights"].abs().max()
    w0e, we = mc.solve_weights(ws.frame(U))
    assert w0e.item() == pytest.approx(w0s.item(), rel=0.06) and rel(we, wv) < 0.08
    # full core on the exact top-k basis: Uᵀ E U = 0, tr E = 0, and the basis condition holds (invariant subspace)
    lam, V = torch.linalg.eigh(A)
    Ue, le = V[:, -K_:], lam[-K_:]
    S1, S2 = lam[:-K_].sum(), lam[:-K_].square().sum()
    z = S2 / S1
    oe = mc.exact_terms(A, 1 / z, Ue, 1 / le - 1 / z)
    assert abs(oe["level"]) < 1e-9 and oe["weights"].abs().max() < 1e-9 and oe["basis"].abs().max() < 1e-9
    assert oe["J"].item() == pytest.approx(1 - math.sqrt((K_ + (S1 * S1 / S2).item()) / D_), rel=1e-10)
    ee = ws.terms(1 / z, Ue, 1 / le - 1 / z)
    scale = (A @ Ue * (1 / le - 1 / z)).norm()                             # ‖A U W‖: the size of the terms that cancel
    assert ee["basis"].norm() < 0.03 * scale and ee["weights"].abs().max() < 0.03 * le.max()


def test_nested_families_are_nested_and_solved_by_their_normal_equations():
    T, Dg, g = _problem()
    A, _ = _target(T, Dg)
    _, U, _ = _point(g)
    fr = mc.exact_frame(A, U)
    Kp = (fr["s"] / (fr["t1"] / D_)).clamp_min(1e-3)                       # a spectrum on the basis (Rayleigh quotients)
    Js = {}
    for name, atoms in mc.nested_families(Kp).items():
        w0, w = mc.solve_atoms(fr, atoms)
        Js[name] = mc.exact_terms(A, w0, U, w)["J"].item()
    w0, w = mc.solve_weights(fr)
    Js["weights"] = mc.exact_terms(A, w0, U, w)["J"].item()
    assert Js["weights"] <= Js["shrink"] + 1e-12 <= Js["level"] + 2e-12


def test_diagonal_fixed_point_reaches_a_equals_b_and_reduces_to_the_mm_multiplier():
    T, Dg, g = _problem()
    M = 0.8 * T + 0.05 * torch.eye(D_, dtype=DT)                           # the raw target (damped)

    def refit(Dv):
        w = Dv.rsqrt()
        A = M * w[:, None] * w[None, :]
        lam, V = torch.linalg.eigh(A)
        U = V[:, -K_:]
        w0, wv = mc.solve_weights(mc.exact_frame(A, U))
        return A, w0, U, wv

    hist = {}
    for alpha in (0.5, 1.0):
        Dv, Js = Dg.clone(), []
        for _ in range(300):
            A, w0, U, wv = refit(Dv)
            t = mc.exact_terms(A, w0, U, wv)
            Js.append(t["J"].item())
            Dv = Dv * mc.diag_step(t["a"], t["b"], alpha)
        hist[alpha] = (Js, ((t["a"] - t["b"]).norm() / t["a"].norm()).item())
    Js, res = hist[0.5]
    assert res < 1e-6 and all(y <= x + 1e-12 for x, y in zip(Js, Js[1:]))   # α = 1/2: monotone here, a = b reached
    assert Js[-1] < Js[0] - 0.01
    J1 = hist[1.0][0]                                                      # α = 1: the same point, also monotone here
    assert J1[-1] == pytest.approx(Js[-1], abs=1e-8) and all(y <= x + 1e-12 for x, y in zip(J1, J1[1:]))
    assert J1[2] < Js[2]                                                    # and faster
    # MM reduction: exact eigenvectors, Y = P / z + U Λ⁻¹ Uᵀ  =>  b / a = (q + z² l) / (z (h + z l))
    w = Dg.rsqrt()
    A = M * w[:, None] * w[None, :]
    lam, V = torch.linalg.eigh(A)
    U, le = V[:, -K_:], lam[-K_:]
    z = lam[:-K_].square().sum() / lam[:-K_].sum()
    t = mc.exact_terms(A, 1 / z, U, 1 / le - 1 / z)
    G = torch.linalg.qr(torch.randn(D_, D_, generator=g, dtype=DT)).Q      # a full probe: q exactly, up to its d / p
    Om = torch.cat([U, G], 1)
    P = torch.eye(D_, dtype=DT) - U @ U.T
    H = P @ A @ P
    q, h, l = (H @ H).diagonal(), H.diagonal(), U.square().sum(1)
    torch.testing.assert_close(t["b"] / t["a"], (q + z * z * l) / (z * (h + z * l)), rtol=1e-9, atol=1e-12)
    mu, z_mm, q_mm, h_mm, _ = mm_diag_multiplier(A @ Om, Om, K_, A.diagonal(), clamp=1e9)
    assert z_mm == pytest.approx(z.item(), rel=1e-9)                        # (d / p) Σ_c over an orthonormal full probe
    torch.testing.assert_close(mu, t["b"] / t["a"], rtol=1e-8, atol=1e-10)


def test_power_step_is_aligned_with_the_basis_descent_direction():
    T, Dg, g = _problem()
    A, _ = _target(T, Dg)
    _, U, _ = _point(g)
    U = torch.linalg.qr(A @ U).Q                                            # a partly converged basis
    w0, wv = mc.solve_weights(mc.exact_frame(A, U))
    t = mc.exact_terms(A, w0, U, wv)
    Un = torch.linalg.qr(A @ U).Q                                           # one more power step
    dU = Un @ (Un.T @ U) - U
    dU = dU - U @ (U.T @ dU)
    assert (dU * t["basis"]).sum() > 0                                      # dL = -4 <δU, (I - UUᵀ) E U W> < 0
    w0n, wn = mc.solve_weights(mc.exact_frame(A, Un))
    assert mc.exact_terms(A, w0n, Un, wn)["J"] < t["J"]
