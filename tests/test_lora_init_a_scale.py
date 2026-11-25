"""--lora_init_a_rule balanced: after the first merged-Frobenius step from B = 0, ||c A0||_F = ||B_1||_F."""
import math

import torch
import torch.nn as nn

from lora_playground.optim import merged_fro_step
from lora_playground.utils import balanced_a_scale, scale_lora_init_a


def _kaiming_A(r, d_in, g):
    bound = 1.0 / math.sqrt(d_in)                        # PEFT: kaiming_uniform_(a=sqrt(5)) -> U(-1/sqrt(d_in), +)
    return (torch.rand(r, d_in, generator=g) * 2 - 1) * bound


def test_balanced_scale_matches_kaiming_closed_form():
    g = torch.Generator().manual_seed(0)
    r, d_in, lr = 64, 4096, 0.2
    c = balanced_a_scale(_kaiming_A(r, d_in, g), lr, scaling=1.0)
    assert abs(c ** 2 / (3 * lr / math.sqrt(r)) - 1) < 0.02


def test_balanced_after_first_merged_fro_step():
    g = torch.Generator().manual_seed(1)
    r, d_in, d_out, lr = 32, 2048, 1024, 0.2
    A0 = _kaiming_A(r, d_in, g)
    c = balanced_a_scale(A0, lr, scaling=1.0)
    A = (c * A0).unsqueeze(0)
    B = torch.zeros(1, d_out, r)
    WA = torch.zeros(1, r, d_in)                         # g_A = Bᵀ G = 0 at B = 0
    WB = torch.linalg.qr(torch.randn(d_out, r, generator=g))[0].unsqueeze(0)   # an msign-like (orthonormal) direction
    dA, dB, s, _ = merged_fro_step(A, B, WA, WB, lr)
    assert dA.abs().max() == 0
    ratio = (A.norm() / dB.norm()).item()
    assert abs(ratio - 1) < 0.05, ratio


class _Lora(nn.Module):
    def __init__(self, r, d_in, d_out, g):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})
        self.scaling = {"default": 1.0}
        with torch.no_grad():
            self.lora_A["default"].weight.copy_(_kaiming_A(r, d_in, g))
            self.lora_B["default"].weight.zero_()


def test_scale_lora_init_a_rules():
    g = torch.Generator().manual_seed(2)
    m = nn.Sequential(_Lora(8, 512, 256, g), _Lora(8, 1024, 512, g))
    A_before = [mod.lora_A["default"].weight.clone() for mod in m]
    out = scale_lora_init_a(m, 0.5)
    assert len(out) == 2 and all(c == 0.5 for _, c in out)
    for mod, a in zip(m, A_before):
        assert torch.allclose(mod.lora_A["default"].weight, 0.5 * a)
    A_before = [mod.lora_A["default"].weight.clone() for mod in m]
    out = scale_lora_init_a(m, 2.0, rule="balanced", lr=0.2)
    for (name, c), mod, a in zip(out, m, A_before):
        assert abs(c / (2.0 * balanced_a_scale(a, 0.2, 1.0)) - 1) < 1e-6
        assert torch.allclose(mod.lora_A["default"].weight, c * a)
