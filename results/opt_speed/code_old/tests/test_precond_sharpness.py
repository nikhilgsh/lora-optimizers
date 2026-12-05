"""lora_playground.precond_sharpness: thresholds, line search, frozen-map reconstruction, AD vs closed form."""
import numpy as np
import pytest
import torch
from torch import nn

from lora_playground import precond_sharpness as ps
from lora_playground.optim import CurvatureWhitenLoRA, LowRankCurvatureWhitenLoRA
from lora_playground.third_party.dimuon import Dimuon


# --------------------------------------------------------------------------------------------- threshold

@pytest.mark.parametrize("mu", [0.0, 0.5, 0.9, 0.95])
@pytest.mark.parametrize("omega", [0.0, 0.5, 0.9, 1.0])
def test_momentum_threshold_matches_companion_radius(mu, omega):
    a = ps.momentum_threshold(mu, omega)
    assert ps.companion_radius(a * 0.999, mu, omega) < 1.0
    assert ps.companion_radius(a * 1.001, mu, omega) > 1.0


def test_momentum_threshold_special_cases():
    assert ps.momentum_threshold(0.0, 1.0) == pytest.approx(2.0)
    assert ps.momentum_threshold(0.9, 1.0) == pytest.approx(2 * 1.9 / 0.1)


# --------------------------------------------------------------------------------------------- line search

def test_critical_multiplier_on_a_parabola():
    a, b = 3.0, 2.0                       # L(c) = a c^2 - b c rises above L(0) for c > b/a
    c, n, L0 = ps.critical_multiplier(lambda c: a * c * c - b * c, binary_steps=12)
    assert c == pytest.approx(b / a, rel=1e-3) and L0 == 0.0 and n < 30


# --------------------------------------------------------------------------------------------- toy quadratic

def test_toy_quadratic_heavy_ball_edge_and_critical_multiplier():
    """Dense quadratic L = 1/2 θᵀGθ, heavy-ball with P = η I. λ1(P^1/2 G P^1/2) = η λ1(G) is the edge: the
    simulated recursion is stable just below momentum_threshold and unstable just above; Lanczos on the nlalib
    sandwich recovers η λ1; the GD step along the top eigenvector has critical multiplier 2/(η λ1)."""
    from nlalib.lanczos import lanczos_full
    from nlalib.polar import Sandwich
    torch.manual_seed(0)
    d = 30
    Qm = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))[0]
    lam = torch.logspace(-2, 1, d, dtype=torch.float64)
    G = (Qm * lam) @ Qm.T
    mu, omega = 0.9, 1.0
    a_max = ps.momentum_threshold(mu, omega)
    for frac, stable in ((0.98, True), (1.02, False)):
        eta = frac * a_max / float(lam.max())
        sand = Sandwich(lambda x, e=eta: (e ** 0.5) * x, lambda x: G @ x)
        res = lanczos_full(sand, torch.randn(d, dtype=torch.float64), d)
        a, b = res["alpha"], res["beta"]
        T = np.diag(a) + np.diag(b[:len(a) - 1], 1) + np.diag(b[:len(a) - 1], -1)
        assert np.linalg.eigvalsh(T).max() == pytest.approx(eta * float(lam.max()), rel=1e-8)
        th = torch.randn(d, dtype=torch.float64)
        m = torch.zeros(d, dtype=torch.float64)
        for _ in range(3000):
            g = G @ th
            m = mu * m + (1 - mu) * g
            th = th - eta * (omega * m + (1 - omega) * g)
        assert (float(th.norm()) < 1e3) == stable
    eta = 0.5
    u = Qm[:, -1]                                    # top eigenvector, eigenvalue lam.max()
    theta0 = u.clone()
    delta = -eta * (G @ theta0)
    c, _, _ = ps.critical_multiplier(lambda c: float(0.5 * (theta0 + c * delta) @ G @ (theta0 + c * delta)),
                                     binary_steps=14)
    assert c == pytest.approx(2.0 / (eta * float(lam.max())), rel=1e-3)
    # directional (Rayleigh) curvature of a linear step <= λ1 of the sandwich
    g = G @ torch.randn(d, dtype=torch.float64)
    Pg = eta * g
    assert float(Pg @ G @ Pg) / float(g @ Pg) <= eta * float(lam.max()) * (1 + 1e-12)


# --------------------------------------------------------------------------------------------- frozen maps

class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = Lora(24, 20, 4)
        self.l2 = Lora(20, 24, 4)


PROD = dict(betas=(0.9, 0.999), delta=1e-4, curvature_beta=0.99, ns_steps=8, polar_method="polar_express",
            cw_picard_iters=1, cw_nesterov=True, precond_method="gram_ns", higham_iters=8, kl_coupled=True,
            soap_v=False, diag_metric=True, use_polar=True)


def _set_grads(m, t):
    g = torch.Generator().manual_seed(1000 + t)
    for p in m.parameters():
        p.grad = torch.randn(p.shape, generator=g)


def _model():
    torch.manual_seed(0)
    m = Tiny()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    return m


def _make_opt(kind, m):
    if kind == "dimuon":
        from lora_playground.utils import collect_lora_pairs
        return Dimuon([p for A, B in collect_lora_pairs(m) for p in (A, B)], lr=1e-2)
    if kind == "polora":
        return CurvatureWhitenLoRA(m, lr=1e-2, **PROD)
    return LowRankCurvatureWhitenLoRA(m, lr=1e-2, **PROD, lowrank_rank=3, lowrank_oversample=2,
                                      lowrank_refresh_every=4)


@pytest.mark.parametrize("kind", ["dimuon", "polora", "nystrom"])
def test_frozen_map_reconstructs_the_applied_step(kind):
    m = _model()
    opt = _make_opt(kind, m)
    for t in range(1, 10):                          # past a Nystrom refresh (every 4)
        _set_grads(m, t)
        opt.step()
    _set_grads(m, 10)
    cap = ps.capture(opt)
    opt.step()
    deltas = [p.detach().float() - p0 for p, p0 in zip(cap["params"], cap["theta0"])]
    fm = ps.build(opt, cap)
    ps.fit_scales(fm, deltas)
    tol = 2e-2 if kind == "dimuon" else 1e-4       # DiMuon's step runs Polar Express in fp16; the map in fp32
    assert max(fm.fit_resid) < tol, fm.fit_resid
    assert min(fm.scales) > 0
    gen = torch.Generator().manual_seed(0)
    assert ps.adjoint_error(fm, gen) < 1e-5
    if kind == "nystrom":
        assert cap["lowrank"], "low-rank state was not captured"


@pytest.mark.parametrize("kind", ["dimuon", "polora", "nystrom"])
def test_jvp_check_is_exact_for_an_exact_polar(kind):
    """With the implemented polar replaced by an SVD msign, forward-mode AD through the map must equal the closed form
    K^T P0 K (validates jvp_vs_closed and the K/K^T pairing)."""
    m = _model()
    opt = _make_opt(kind, m)
    for t in range(1, 10):
        _set_grads(m, t)
        opt.step()
    _set_grads(m, 10)
    fm = ps.build(opt, ps.capture(opt))

    def msign(Z):
        U, _, Vh = torch.linalg.svd(Z.double(), full_matrices=False)
        return (U @ Vh).float()
    fm.polar = [msign] * len(fm.q)
    err = ps.jvp_vs_closed(fm, torch.Generator().manual_seed(1))
    assert max(err) < 1e-4, err


def test_unsupported_branch_is_refused():
    m = _model()
    opt = CurvatureWhitenLoRA(m, lr=1e-2, **{**PROD, "cw_picard_iters": 2})
    _set_grads(m, 1)
    with pytest.raises(ValueError, match="cw_picard_iters"):
        ps.capture(opt)
