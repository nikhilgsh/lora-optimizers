"""lora_playground.momentum_model on synthetic problems (CPU, float64).

Checked:
- ema_coeffs (a, b²) match a Monte Carlo of the optimizer's recursions (stored EMA, cw_nesterov lookahead, bias-corrected),
  at finite t and stationary, and the stationary values at β = 0.9;
- split_signal_noise recovers ‖ḡ‖², r tr Σ and Σ from two independent noisy passes of a known (ḡ, Σ);
- cross_cos2 and cos2_pred agree with the empirical cos²(M, ḡ) of sampled momenta; span_frac_pred likewise;
- surrogate_jt_signal reduces to metric_oracle.surrogate_jt at C = r T and is 0 for Q̂ = T.
"""
import math

import torch

from lora_playground import metric_oracle as mo
from lora_playground import momentum_model as mm

DT = torch.float64


def _recursions(beta, t, n, gbar=1.0, gen=None):
    """Scalar Monte Carlo: n chains, g_s = gbar + N(0, 1); returns (m_t, m̂_t, m_t / (1 - β^t))."""
    m = torch.zeros(n, dtype=DT)
    for _ in range(t):
        g = gbar + torch.randn(n, dtype=DT, generator=gen)
        m = beta * m + (1 - beta) * g
    mhat = beta * m + (1 - beta) * g
    return m, mhat, m / (1 - beta ** t)


def test_ema_coeffs_match_recursions():
    gen = torch.Generator().manual_seed(0)
    beta, n = 0.9, 400_000
    for t in (1, 3, 40):
        m, mhat, mbc = _recursions(beta, t, n, gen=gen)
        for kind, x in (("ema", m), ("nesterov", mhat), ("bc", mbc)):
            a, b2 = mm.ema_coeffs(beta, t, kind)
            assert abs(x.mean().item() - a) < 5 * math.sqrt(b2 / n) + 1e-12, (kind, t)
            assert abs(x.var().item() / b2 - 1) < 0.02, (kind, t, x.var().item(), b2)


def test_ema_coeffs_stationary():
    a, b2 = mm.ema_coeffs(0.9)
    assert a == 1 and abs(b2 - 0.1 / 1.9) < 1e-15
    a, b2 = mm.ema_coeffs(0.9, kind="nesterov")
    assert a == 1 and abs(b2 - (0.19 ** 2 + 0.1 * 0.9 ** 4 / 1.9)) < 1e-15
    for kind in ("ema", "nesterov", "bc"):
        a_t, b2_t = mm.ema_coeffs(0.9, 400, kind)
        a_s, b2_s = mm.ema_coeffs(0.9, None, kind)
        assert abs(a_t - a_s) < 1e-12 and abs(b2_t - b2_s) < 1e-12
    assert abs(mm.snr_gain(0.9) - 19.0) < 1e-12


def _truth(d=16, r=6, n_pass=4000, seed=0):
    g = torch.Generator().manual_seed(seed)
    gbar = torch.randn(r, d, dtype=DT, generator=g) * 0.3
    L = torch.randn(d, d, dtype=DT, generator=g) / d ** 0.5
    Sigma = L @ L.T + 0.1 * torch.eye(d, dtype=DT)
    Sh = mo.sym_pow(Sigma, 0.5)
    T = gbar.T @ gbar / r + Sigma
    passes = [gbar + torch.randn(r, d, dtype=DT, generator=g) @ Sh / n_pass ** 0.5 for _ in range(2)]
    return gbar, Sigma, Sh, T, passes, g


def test_split_signal_noise_recovers_truth():
    gbar, Sigma, _, T, (G1, G2), _ = _truth()
    r = gbar.shape[0]
    out = mm.split_signal_noise(T, G1, G2)
    s2 = (gbar * gbar).sum().item()
    assert abs(out["s2"] / s2 - 1) < 0.02
    assert abs(out["rtrS"] / (r * Sigma.trace().item()) - 1) < 0.02
    assert abs((out["gbar"] ** 2).sum().item() - out["s2"]) < 1e-9
    assert (out["Sigma"] - Sigma).norm() / Sigma.norm() < 0.05
    assert torch.allclose(out["Sigma_half"] @ out["Sigma_half"], out["Sigma"], atol=1e-10)


def test_cos2_and_span_predictions():
    gbar, Sigma, Sh, T, (G1, G2), g = _truth(d=64, r=4)
    r = gbar.shape[0]
    for kind in ("ema", "nesterov"):
        a, b2 = mm.ema_coeffs(0.9, None, kind)
        M = mm.sample_momenta(20000, gbar, Sh, a, b2 ** 0.5, gen=g)
        emp = (((M * gbar).sum((-2, -1)) ** 2) / ((M * M).sum((-2, -1)) * (gbar * gbar).sum())).mean().item()
        s2 = (gbar * gbar).sum().item()
        pred = mm.cos2_pred(s2, r * Sigma.trace().item(), a, b2, (gbar @ Sigma * gbar).sum().item())
        assert abs(pred / emp - 1) < 0.05, (kind, pred, emp)
        assert abs(mm.cross_cos2(M, G1, G2).mean().item() / emp - 1) < 0.05
        P = torch.linalg.qr(gbar.T).Q
        P = P @ P.T
        emp_f = ((M @ P) ** 2).sum((-2, -1)).mean() / (M * M).sum((-2, -1)).mean()
        pf = mm.span_frac_pred(((gbar @ P) ** 2).sum().item(), r * (P @ Sigma).trace().item(),
                               s2, r * Sigma.trace().item(), a, b2)
        assert abs(pf / emp_f.item() - 1) < 0.02


def test_surrogate_jt_signal_reduces_to_noise_surrogate():
    g = torch.Generator().manual_seed(3)
    d, k, r = 20, 3, 5
    L = torch.randn(d, d, dtype=DT, generator=g)
    T = L @ L.T / d + 0.2 * torch.eye(d, dtype=DT)
    ds = (torch.rand(d, dtype=DT, generator=g) + 0.5).sqrt()
    U = torch.linalg.qr(torch.randn(d, k, dtype=DT, generator=g)).Q
    K = torch.rand(k, dtype=DT, generator=g) * 3 + 0.2
    assert abs(mm.surrogate_jt_signal(T, ds, U, K, r * T) - mo.surrogate_jt(T, ds, U, K)) < 1e-12
    # Q̂ = T exactly (D = diag-free: use the eigenbasis with k = d) gives 0 for any C
    w, V = torch.linalg.eigh(T)
    one = torch.ones(d, dtype=DT)
    C = torch.randn(r, d, dtype=DT, generator=g)
    C = C.T @ C + T
    assert abs(mm.surrogate_jt_signal(T, one, V, w, C)) < 1e-10
    # pure signal (rank-r C): the diagonal-only metric is penalised less when ḡ lies in a direction where Q̂^-1 T ∝ I
    e = torch.zeros(1, d, dtype=DT)
    e[0, 0] = 1.0
    Tdiag = torch.diag(torch.rand(d, dtype=DT, generator=g) + 0.5)
    assert abs(mm.surrogate_jt_signal(Tdiag, Tdiag.diagonal().sqrt() * 3, V[:, :k], torch.ones(k, dtype=DT),
                                      e.T @ e)) < 1e-12


def test_spearman():
    assert abs(mm.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(mm.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
