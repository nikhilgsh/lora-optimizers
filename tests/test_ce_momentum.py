"""scripts/toy/ce_momentum.py: DimuonPow (conditioner power knob) equals the vendored DiMuon at power 1/4, power 1/2
differs, and the pre-polar capture leaves the real optimizer untouched and is linear in the gradient. CPU-only."""
import os
import sys

import torch

TOY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "toy")
if TOY not in sys.path:
    # scripts/toy is a directory of sibling-importing scripts, not an installable package (as test_toy_batched.py)
    sys.path.insert(0, TOY)

import ce_momentum as cm  # noqa: E402
from lora_playground.third_party.dimuon import Dimuon  # noqa: E402


def _params(seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(8, 24, generator=g) * 0.1),     # A-like (r, d_in)
            torch.nn.Parameter(torch.randn(8, 24, generator=g) * 0.1),
            torch.nn.Parameter(torch.randn(32, 8, generator=g) * 0.1)]     # B-like (d_out, r)


def _run(opt_cls, steps=12, beta1=0.5, **kw):
    ps = _params(0)
    opt = opt_cls(ps, lr=0.05, beta1=beta1, precision="fp32", **kw)
    g = torch.Generator().manual_seed(1)
    for _ in range(steps):
        for p in ps:
            p.grad = torch.randn(p.shape, generator=g)
        opt.step()
    return ps, opt


def test_power_quarter_equals_reference():
    for beta1 in (0.9, 0.5):
        ref, _ = _run(Dimuon, beta1=beta1)
        cp, _ = _run(cm.DimuonPow, beta1=beta1, power=0.25)
        for a, b in zip(ref, cp):
            assert torch.equal(a, b)


def test_power_half_differs():
    ref, _ = _run(Dimuon)
    p2, _ = _run(cm.DimuonPow, power=0.5)
    assert max((a - b).abs().max().item() for a, b in zip(ref, p2)) > 1e-4


def test_capture_is_side_effect_free_and_linear():
    ps, opt = _run(cm.DimuonPow, power=0.5)
    snap = [p.detach().clone() for p in ps]
    mom = [opt.state[p]["momentum"].clone() for p in ps]
    g = torch.Generator().manual_seed(2)
    gm = [torch.randn(p.shape, generator=g) for p in ps]
    gb = [torch.randn(p.shape, generator=g) for p in ps]
    X0 = cm.capture_X(opt, ps, gm, "cpu")
    X1 = cm.capture_X(opt, ps, [u + v for u, v in zip(gm, gb)], "cpu")
    X2 = cm.capture_X(opt, ps, [u + 2 * v for u, v in zip(gm, gb)], "cpu")
    assert all(torch.equal(a, p) for a, p in zip(snap, ps))
    assert all(torch.equal(m, opt.state[p]["momentum"]) for m, p in zip(mom, ps))
    for j, (a, b, c, p) in enumerate(zip(X0, X1, X2, ps)):
        Y = b - a
        assert ((c - a - 2 * Y).norm() / (2 * Y).norm()).item() < 1e-5
        st = opt.state[p]["momentum"].float()       # Y ∝ left · ḡ · right with the old-momentum conditioners
        L = opt._cond(st[None], -1)[0]
        R = opt._cond(st[None], -2)[0]
        Z = (L[:, None] * gb[j] * R[None, :]).double()
        assert (Y * Z).sum().item() / (Y.norm() * Z.norm()).item() > 1 - 1e-6
