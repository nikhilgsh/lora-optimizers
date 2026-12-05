"""KFAC rank-side factors (lora_playground.kfac_rside) and the CE toy's dimuon_kfr*_mfro variants.

1. On a tiny LoRA layer in float64, C_A = mean_t hdot_t hdot_tᵀ (hdot = dL_t/dh_t from autograd per example, h = A x)
   equals s² Bᵀ E[delta deltaᵀ] B, and C_B = mean_t h_t h_tᵀ equals A Sigma_x Aᵀ.
2. The runner's analytic per-example (input, dL/dy) of both toy modules (kfr_acts) gives the same factors as
   autograd per-example gradients through the toy Net (float64).
3. With damping so large that C^-p is a multiple of I, a KFR cell's trajectory equals dimuon_mfro's (the conditioner
   is the only change), and with the production damping it differs; condition-number probes are recorded.
"""
import argparse
import os
import sys

import pytest
import torch
import torch.nn as nn

from lora_playground.kfac_rside import rside_factors

TOY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "toy")


@pytest.fixture(scope="module")
def mods():
    # scripts/toy holds sibling-importing scripts, not a package (as tests/test_toy_batched.py)
    sys.path.insert(0, TOY)
    import lora_teacher_ce as ce
    import lora_teacher_ce_batched as tb
    yield ce, tb
    sys.path.remove(TOY)


def test_rside_factors_match_per_example_autograd():
    g = torch.Generator().manual_seed(0)
    d_in, d_out, r, n, s = 7, 5, 3, 64, 0.5
    dt = torch.float64
    W = torch.randn(d_out, d_in, generator=g, dtype=dt)
    A = torch.randn(r, d_in, generator=g, dtype=dt)
    B = torch.randn(d_out, r, generator=g, dtype=dt)
    X = torch.randn(n, d_in, generator=g, dtype=dt) @ torch.randn(d_in, d_in, generator=g, dtype=dt)
    Y = torch.randint(0, d_out, (n,), generator=g)
    y = X @ W.T
    h = (X @ A.T).requires_grad_(True)                 # per-example h_t = A x_t
    out = y + s * h @ B.T
    out.retain_grad()
    nn.functional.cross_entropy(out, Y, reduction="sum").backward()    # sum: row t of each grad is dL_t / d(.)_t
    hdot, delta = h.grad, out.grad
    CA_ag = hdot.T @ hdot / n
    CB_ag = h.detach().T @ h.detach() / n
    CA, CB = rside_factors(A[None], B[None], X[None], delta[None], s)
    assert CA.dtype == dt
    torch.testing.assert_close(CA[0], CA_ag, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(CA[0], s ** 2 * B.T @ (delta.T @ delta / n) @ B, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(CB[0], CB_ag, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(CB[0], A @ (X.T @ X / n) @ A.T, rtol=1e-12, atol=1e-12)


def tiny_ns(ce, **over):
    ap = argparse.ArgumentParser()
    ce.add_args(ap)
    a_ = ap.parse_args([])
    a_.__dict__.update(dict(N=400, d_in=16, d_h=16, V=32, r=4, kstar=4, k=4, oversample=4, n_eval=256,
                            base_scale=1.0, delta_scale=0.3, T_ref=0))
    a_.__dict__.update(over)
    return a_


@pytest.mark.parametrize("opt", ["dimuon_kfr_mfro_p2", "dimuon_kfrt_mfro_p4"])
def test_kfr_acts_match_autograd_through_toy_net(mods, opt):
    ce, tb = mods
    c = tiny_ns(ce, opt=opt, B=8, m=4, lr=0.1, seed=0, beta1=0.9)
    pb = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v)
          for k, v in ce.make_problem(c, "cpu").items()}
    net = ce.Net(c.d_in, c.d_h, c.V, c.r, 0).double()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():                              # nonzero B so C_A is not trivially 0
        for m in (net.m1, net.m2):
            m.lora_B["default"].weight.copy_(0.3 * torch.randn(m.lora_B["default"].weight.shape, generator=g))
    x, p = ce.sample(pb, c, c.B * c.m, torch.Generator().manual_seed(2), "cpu")
    x = x.double()
    Y = torch.multinomial(p.double(), 1, generator=torch.Generator().manual_seed(3)).squeeze(1)
    mods_ = (net.m1, net.m2)
    A = [m.lora_A["default"].weight.detach() for m in mods_]
    B = [m.lora_B["default"].weight.detach() for m in mods_]
    s = net.m1.scale
    M1 = pb["W1"] + s * B[0] @ A[0]
    M2 = pb["W2"] + s * B[1] @ A[1]
    h = x @ M1.T
    logits = h @ M2.T + pb["b"][None]
    c.g_kfr = torch.Generator().manual_seed(4)
    (a1, a2), = tb.kfr_acts(x[None], h[None], logits[None], M2[None], Y[None], [c])
    # autograd reference: explicit LoRA intermediates u_k = A_k (input), per-example labels as kfr_acts used them
    lab = Y
    if tb.KFR_VARIANTS[opt][1] == "true":
        lab = torch.multinomial(torch.softmax(logits.float(), -1), 1,
                                generator=torch.Generator().manual_seed(4)).squeeze(1)
    u1 = (x @ A[0].T).requires_grad_(True)
    hh = x @ pb["W1"].T + s * u1 @ B[0].T
    u2 = (hh @ A[1].T)
    u2.retain_grad()
    z = hh @ pb["W2"].T + s * u2 @ B[1].T + pb["b"][None]
    nn.functional.cross_entropy(z, lab, reduction="sum").backward()
    n = x.shape[0]
    for k, ((X_in, D), u) in enumerate(((a1, u1), (a2, u2))):
        CA, CB = rside_factors(A[k][None], B[k][None], X_in[None].double(), D[None].double(), s)
        torch.testing.assert_close(CA[0], u.grad.T @ u.grad / n, rtol=1e-5, atol=1e-10)   # softmax in float32
        torch.testing.assert_close(CB[0], u.detach().T @ u.detach() / n, rtol=1e-10, atol=1e-12)


def test_kfr_reduces_to_dimuon_mfro_at_huge_damping(mods, monkeypatch):
    ce, tb = mods
    rec = [i / 10 for i in range(1, 11)]
    # lr 0.01: at lr 0.1 the float32 rounding of the (scalar) conditioner product alone moves the KL by ~1e-4
    cells = [tiny_ns(ce, opt=o, B=4, m=2, lr=0.01, seed=0, beta1=0.9)
             for o in ("dimuon_mfro", "dimuon_kfr_mfro_p2", "dimuon_kfrt_mfro_p4")]
    monkeypatch.setattr(tb, "KFR_DAMP", 1e12)
    ra = tb.run_batch(cells, "cpu", rec)
    for r in ra[1:]:
        assert max(abs(k1 - k2) for (_, k1, _), (_, k2, _) in zip(ra[0]["curve"], r["curve"])) < 1e-5
    monkeypatch.setattr(tb, "KFR_DAMP", 1e-3)
    rb = tb.run_batch(cells, "cpu", rec)
    for r in rb[1:]:
        assert max(abs(k1 - k2) for (_, k1, _), (_, k2, _) in zip(rb[0]["curve"], r["curve"])) > 1e-4
        kf = [p for p in r["probes"] if p["kind"] == "kfr"]
        assert len(kf) == 2 * len(rec) and {p["slot"] for p in kf} == {"m1", "m2"}
        assert all(p["kappa_CB"] >= p["kappa_CB_damped"] >= 1 for p in kf)
        assert r["knobs"]["kfr_damp"] == 1e-3 and r["mfro_steps"] == 2 * (cells[0].N // cells[0].B)
