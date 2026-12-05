"""CPU checks of scripts/analysis/mean_rms_probe.py: positional c_t sums to u1^T G v1, weighting loss_s by rms_s^k
equals weighting loss token s's own gradient contribution, and the read-out ratios."""
import importlib.util
import math
import pathlib

import numpy as np
import torch

_p = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "mean_rms_probe.py"
_spec = importlib.util.spec_from_file_location("mean_rms_probe", _p)
mrp = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mrp)


def _toy(seed=0, S=7, d_in=5, d=4, V=6):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(S, d_in, generator=g)
    W1 = torch.randn(d, d_in, generator=g, requires_grad=True)
    mix = torch.tril(torch.rand(S, S, generator=g)); mix = mix / mix.sum(1, keepdim=True)   # causal cross-position mixing
    Wu = torch.randn(V, d, generator=g)
    y_lab = torch.randint(0, V, (S,), generator=g)
    u = torch.randn(d, generator=g); u = u / u.norm()
    v = torch.randn(d_in, generator=g); v = v / v.norm()

    def fwd(Wa):
        y = x @ Wa.T                       # "down_proj" output, (S, d)
        h = mix @ y + y                    # residual stream at the final norm input
        rms = h.square().mean(-1).sqrt()
        logits = (h / rms[:, None]) @ Wu.T
        ls = torch.nn.functional.cross_entropy(logits, y_lab, reduction="none")
        return y, rms, ls
    return x, W1, u, v, fwd


def test_positional_sum_equals_projected_gradient():
    x, W1, u, v, fwd = _toy()
    y, rms, ls = fwd(W1)
    G, = torch.autograd.grad(ls.sum(), W1, retain_graph=True)
    dy, = torch.autograd.grad(ls.sum(), y)
    row, c = mrp.token_terms(dy @ u, x @ v, rms.detach(), torch.ones_like(rms, dtype=torch.bool))
    assert math.isclose(row["P0_all"], (u @ G @ v).item(), rel_tol=1e-5)
    assert math.isclose(c.sum().item(), row["P0"], rel_tol=1e-6)


def test_weighted_loss_equals_per_token_weighting():
    x, W1, u, v, fwd = _toy(seed=1)
    y, rms, ls = fwd(W1)
    r = rms.detach()
    for k in (1, 2):
        Gk, = torch.autograd.grad((ls * r.pow(k)).sum(), W1, retain_graph=True)
        per_tok = 0.0
        for s in range(len(ls)):           # exact per-loss-token attribution, one backward each
            Gs, = torch.autograd.grad(ls[s], W1, retain_graph=True)
            per_tok += r[s].item() ** k * (u @ Gs @ v).item()
        assert math.isclose((u @ Gk @ v).item(), per_tok, rel_tol=1e-5)


def test_readout_and_jackknife():
    rng = np.random.default_rng(0)
    n = 32
    rms = 0.5
    ps = {"S0": rng.uniform(1, 2, n), "n_tok": np.full(n, 100.0), "rms2_tgt": np.full(n, 100 * rms ** 2),
          "P0": rng.uniform(1, 2, n), "P0_all": rng.uniform(1, 2, n), "Q0": rng.uniform(1, 2, n)}
    # constant rms: every ratio is exactly 1
    ps.update(S1=ps["S0"] * rms, S2=ps["S0"] * rms ** 2, P1=ps["P0"] * rms, P2=ps["P0"] * rms ** 2,
              Q2=ps["Q0"] * rms ** 2)
    full, se = mrp.jackknife(ps, mrp.readout, 8)
    for k in ("rho_exact_1", "rho_exact_2", "rho_pos_1", "rho_pos_2", "rho_noise"):
        assert abs(full[k] - 1) < 1e-12 and se[k] < 1e-12
    assert math.isclose(full["m_res"], rms ** 2)
    assert se["sigma1_hat"] > 0
