"""CPU tests of lora_playground.longrun_quadratic (tiny synthetic sides, float64)."""
import torch

from lora_playground.longrun_quadratic import (candidate_rules, excess_loss, lr_factor, make_start, psd_sqrt,
                                               simulate, tune)
from lora_playground.metric_oracle import dense_step, lowrank_step, sym_pow

DT = torch.float64


def _spd(d, cond, seed):
    g = torch.Generator().manual_seed(seed)
    V = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=DT)).Q
    w = torch.logspace(0, -torch.log10(torch.tensor(cond)).item(), d, dtype=DT)
    return (V * w) @ V.T


def test_dense_noise_free_small_lr_monotone():
    d, r = 24, 4
    H = _spd(d, 100.0, 0)
    gbar = torch.randn(r, d, generator=torch.Generator().manual_seed(1), dtype=DT)
    Y0 = make_start(H, gbar)
    assert torch.allclose(Y0 @ H, gbar)
    rule = lambda M: dense_step(M, sym_pow(H, -0.5))
    T = 200
    lr = 0.2 * Y0.norm().item() / T                       # total path << distance to the optimum
    o = simulate(rule, H, Y0, None, torch.tensor([lr]), 1, T, evals=[T], trace_every=1)
    tr = torch.cat([torch.tensor([o["L0"]]), o["trace"][:, 0]])
    assert (tr[1:] < tr[:-1]).all(), "loss must decrease every step"
    assert tr[-1] < 0.9 * tr[0]


def test_dense_fastest_noise_free():
    # r = 1: the dense step is the (normalized) Newton direction, a straight line to the optimum.
    d, r, T = 32, 1, 60
    H = _spd(d, 1e3, 2)
    gbar = torch.randn(r, d, generator=torch.Generator().manual_seed(3), dtype=DT)
    Y0 = make_start(H, gbar)
    ds = H.diagonal().sqrt()
    w, V = torch.linalg.eigh(H / ds[:, None] / ds[None, :])
    k = 4
    forms = {"identity": (torch.ones(d, dtype=DT), V[:, :k], torch.ones(k, dtype=DT)),
             "diag": (ds, V[:, -k:], torch.ones(k, dtype=DT)),
             "diag_top4": (ds, V[:, -k:].contiguous(), w[-k:])}
    rules = candidate_rules(forms, sym_pow(H, -0.5))
    s0 = Y0.norm().item()
    grid = [s0 / T * 2 ** (j / 2) for j in range(-6, 5)]
    best = {n: tune(f, H, Y0, None, grid, 1, T, [T])["best"][T] for n, f in rules.items()}
    for n, b in best.items():
        assert b["interior"], (n, b)
    for n in forms:
        assert best["dense"]["mean"] < 0.5 * best[n]["mean"], (n, best[n]["mean"], best["dense"]["mean"])


def test_seed_reproducible_and_noise_covariance():
    d, r = 16, 3
    H = _spd(d, 10.0, 4)
    Sig = _spd(d, 5.0, 5)
    Sh = psd_sqrt(Sig)
    assert torch.allclose(Sh @ Sh, Sig)
    Y0 = make_start(H, torch.randn(r, d, generator=torch.Generator().manual_seed(6), dtype=DT))
    rule = lambda M: dense_step(M, sym_pow(H, -0.5))
    lrs = torch.tensor([0.01, 0.03])
    a = simulate(rule, H, Y0, Sh, lrs, 4, 30, [10, 30], seed=7)
    b = simulate(rule, H, Y0, Sh, lrs, 4, 30, [10, 30], seed=7)
    c = simulate(rule, H, Y0, Sh, lrs, 4, 30, [10, 30], seed=8)
    assert torch.equal(a["excess"][30], b["excess"][30])
    assert not torch.allclose(a["excess"][30], c["excess"][30])
    # common random numbers: an lr's chains do not depend on the other lrs of the grid
    s = simulate(rule, H, Y0, Sh, lrs[1:], 4, 30, [30], seed=7)
    assert torch.allclose(s["excess"][30][0], a["excess"][30][1])
    # the noise rows have covariance Σ
    g = torch.Generator().manual_seed(9)
    E = torch.randn(20000, d, generator=g, dtype=DT) @ Sh
    assert (E.T @ E / E.shape[0] - Sig).abs().max() < 0.08 * Sig.diagonal().max()


def test_momentum_matches_hand_recursion():
    d, r = 8, 2
    H = _spd(d, 10.0, 10)
    Y0 = make_start(H, torch.randn(r, d, generator=torch.Generator().manual_seed(11), dtype=DT))
    rule = lambda M: M                                     # identity step: u = m̂ / ||m̂||
    lr, beta = 0.05, 0.9
    o = simulate(rule, H, Y0, None, torch.tensor([lr]), 1, 5, [5], beta=beta)
    Y, m = Y0.clone(), torch.zeros_like(Y0)
    for _ in range(5):
        g = Y @ H
        m = beta * m + (1 - beta) * g
        mh = beta * m + (1 - beta) * g
        Y = Y - lr * mh / mh.norm()
    assert torch.allclose(o["excess"][5][0, 0], excess_loss(Y, H))


def test_wsd_factor_and_lowrank_rule():
    assert lr_factor("const", 7, 10) == 1.0
    assert lr_factor("wsd", 4, 10) == 1.0 and lr_factor("wsd", 5, 10) == 1.0 and abs(lr_factor("wsd", 9, 10) - 0.2) < 1e-12
    d, r, k = 12, 2, 3
    H = _spd(d, 20.0, 12)
    ds = H.diagonal().sqrt()
    w, V = torch.linalg.eigh(H / ds[:, None] / ds[None, :])
    rules = candidate_rules({"full": (ds, V, w)}, sym_pow(H, -0.5))  # k = d: the form is H exactly
    M = torch.randn(3, r, d, generator=torch.Generator().manual_seed(13), dtype=DT)
    assert torch.allclose(rules["full"](M), rules["dense"](M), atol=1e-8)
    assert torch.allclose(rules["full"](M), lowrank_step(M, ds, V, w))


def test_msign_ns_matches_eigh():
    from lora_playground.longrun_quadratic import msign_ns
    from lora_playground.metric_oracle import msign
    g = torch.Generator().manual_seed(14)
    X = torch.randn(5, 6, 40, generator=g, dtype=DT) * torch.logspace(0, -2, 40, dtype=DT)
    assert (msign_ns(X, tol=1e-10) - msign(X)).abs().max() < 1e-8
    X32 = X.float()
    assert ((msign_ns(X32) - msign(X32)).norm() / msign(X32).norm()) < 1e-4
