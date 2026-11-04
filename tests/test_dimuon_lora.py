"""Dimuon baseline = the vendored batched reference (github.com/catid/dimuon), run verbatim.

Pins the wiring (every LoRA factor, reference defaults, only lr from the run), checks
that the batched copy reproduces the per-factor reverse-engineered update
(github.com/anpaure/dimuon) over several steps, and that each factor step has the
reference Frobenius norm lr * sqrt(r) * (r/32)^0.175.
"""
import copy
import math

import torch
import torch.nn as nn

from lora_playground.optim import build_optimizer
from lora_playground.third_party.dimuon import Dimuon as _DimuonRef
from lora_playground.third_party.dimuon_anpaure import Dimuon as _DimuonPerFactor


class _FakeLoRALinear(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})
        nn.init.kaiming_uniform_(self.lora_A["default"].weight)
        nn.init.normal_(self.lora_B["default"].weight, std=0.05)

    def forward(self, x):
        return x @ self.lora_A["default"].weight.T @ self.lora_B["default"].weight.T


class _TinyLoRAModel(nn.Module):
    # three layers, two of them same-shaped, so the batched path groups factors
    def __init__(self, d=16, r=4):
        super().__init__()
        self.l0 = _FakeLoRALinear(d, d, r)
        self.l1 = _FakeLoRALinear(d, d, r)
        self.l2 = _FakeLoRALinear(d, 24, r)

    def forward(self, x):
        return self.l2(self.l1(self.l0(x)))


def _lora_params(m):
    return [p for n, p in m.named_parameters() if "lora_" in n]


def test_dispatch_and_reference_defaults():
    torch.manual_seed(0)
    m = _TinyLoRAModel()
    opt = build_optimizer(m, "dimuon-lora", lr=1e-2)
    assert type(opt) is _DimuonRef
    assert opt.param_groups[0]["lr"] == 1e-2
    assert opt.param_groups[0]["beta1"] == 0.9
    assert opt.grad_clip_norm == 0.0 and opt.precision == "fp16" and opt.damping == 1e-4
    assert opt.momentum_dtype == torch.bfloat16
    got = {id(p) for g in opt.param_groups for p in g["params"]}
    assert got == {id(p) for p in _lora_params(m)}  # every A and B, nothing else


def test_batched_matches_per_factor_reference():
    torch.manual_seed(0)
    m1 = _TinyLoRAModel()
    m2 = copy.deepcopy(m1)
    o1 = build_optimizer(m1, "dimuon-lora", lr=1e-2)
    o2 = _DimuonPerFactor(_lora_params(m2), lr=1e-2)
    for step in range(5):
        torch.manual_seed(100 + step)
        x, y = torch.randn(8, 16), torch.randn(8, 24)
        for m, o in ((m1, o1), (m2, o2)):
            o.zero_grad()
            ((m(x) - y) ** 2).mean().backward()
            o.step()
    for (n, a), b in zip(m1.named_parameters(), m2.parameters()):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-5), n


def test_factor_step_norm_law():
    torch.manual_seed(0)
    r, lr = 4, 1e-2
    m = _TinyLoRAModel(r=r)
    opt = build_optimizer(m, "dimuon-lora", lr=lr)
    before = [p.detach().clone() for p in _lora_params(m)]
    ((m(torch.randn(8, 16)) - torch.randn(8, 24)) ** 2).mean().backward()
    opt.step()
    want = lr * math.sqrt(r) * (r / 32) ** 0.175
    for p0, p in zip(before, _lora_params(m)):
        assert math.isclose((p - p0).norm().item(), want, rel_tol=1e-4)
