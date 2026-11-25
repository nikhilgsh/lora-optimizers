"""--lora_init_a_rule whitened: A ends metric-orthonormal and balanced, B stays 0, RNG state is restored."""
import math
from types import SimpleNamespace

import torch
import torch.nn as nn

from lora_playground.init_whiten import _step1_direction, whitened_a_init


class _LoraLinear(nn.Module):
    def __init__(self, d_in, d_out, r, g):
        super().__init__()
        self.base = nn.Linear(d_in, d_out, bias=False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})
        self.scaling = {"default": 1.0}
        with torch.no_grad():
            self.base.weight.copy_(torch.randn(d_out, d_in, generator=g) / math.sqrt(d_in))
            self.lora_A["default"].weight.copy_((torch.rand(r, d_in, generator=g) * 2 - 1) / math.sqrt(d_in))
            self.lora_B["default"].weight.zero_()
        self.base.weight.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + self.lora_B["default"](self.lora_A["default"](x))


class _Toy(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.l1 = _LoraLinear(64, 48, 8, g)
        self.l2 = _LoraLinear(48, 32, 8, g)

    def forward(self, x, y):
        out = self.l2(torch.tanh(self.l1(x)))
        return SimpleNamespace(loss=((out - y) ** 2).mean())


def _batches(g, n=3):
    # anisotropic inputs so the input metric is far from the identity
    scale = torch.logspace(0, -2, 64)
    return [dict(x=torch.randn(16, 64, generator=g) * scale, y=torch.randn(16, 32, generator=g)) for _ in range(n)]


def test_whitened_init_properties():
    g = torch.Generator().manual_seed(0)
    model = _Toy(g)
    batches = _batches(g)
    lr, delta = 0.2, 1e-4
    torch.manual_seed(123)
    rng_before = torch.get_rng_state()
    info = whitened_a_init(model, batches, [1, 1, 1], lr=lr, delta=delta)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert len(info) == 2
    for name, c, iso_before, iso_after in info:
        assert abs(iso_after - 1) < 1e-4, (name, iso_after)
        assert iso_before < 0.95, (name, iso_before)          # anisotropic inputs: the PEFT A0 is not whitened
    for mod in (model.l1, model.l2):
        assert mod.lora_B["default"].weight.abs().max() == 0
    # balance: ||A|| equals the step-1 B norm the merged Frobenius rule would take from this A
    for p in model.parameters():
        p.grad = None
    sum(model(**b).loss / 3 for b in batches).backward()
    for mod in (model.l1, model.l2):
        A = mod.lora_A["default"].weight.detach()
        d = _step1_direction(A, mod.lora_B["default"].weight.grad, delta)
        s1 = lr / (d @ A).norm()
        assert abs((A.norm() / s1).item() - 1) < 1e-3


def test_whitened_init_peft_norm():
    g = torch.Generator().manual_seed(1)
    model = _Toy(g)
    norms = [m.lora_A["default"].weight.norm().item() for m in (model.l1, model.l2)]
    info = whitened_a_init(model, _batches(g), [1, 1, 1], lr=0.2, delta=1e-4, norm="peft")
    for (name, c, _, iso_after), m, n0 in zip(info, (model.l1, model.l2), norms):
        assert abs(iso_after - 1) < 1e-4
        assert abs(m.lora_A["default"].weight.norm().item() / n0 - 1) < 1e-5
