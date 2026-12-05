"""cw_fro_magnitude: CurvatureWhitenLoRA with the spectral-norm magnitude rule replaced by a per-factor
Frobenius rule ||dX||_F = lr (DiMuon-style). Direction unchanged: at step 1 (identical state) the normalized
factor steps equal the spectral-rule run's. CPU, tiny, deterministic."""
import pytest
import torch
import torch.nn as nn

from lora_playground.optim import CurvatureWhitenLoRA


class _LoraLin(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = _LoraLin(32, 16, 4)
        self.l2 = _LoraLin(16, 48, 4)


def _steps(precond, fro, lr=1e-2, n_steps=4):
    torch.manual_seed(0)
    model = _Model()
    for mod in (model.l1, model.l2):
        mod.lora_B["default"].weight.data.zero_()
    opt = CurvatureWhitenLoRA(
        model, lr=lr, use_polar=True, kl_coupled=True, diag_metric=True, soap_v=False, cw_nesterov=True,
        delta=1e-4, precond_method="gram_ns", polar_method="polar_express", precond=precond,
        cw_fro_magnitude=fro)
    g = torch.Generator().manual_seed(1)
    out = []
    for _ in range(n_steps):
        pre = [(A.detach().clone(), B.detach().clone()) for A, B in opt.pairs]
        for A, B in opt.pairs:
            A.grad = torch.randn(A.shape, generator=g)
            B.grad = torch.randn(B.shape, generator=g)
        opt.step()
        out.append([(A.detach() - A0, B.detach() - B0) for (A, B), (A0, B0) in zip(opt.pairs, pre)])
    return out


@pytest.mark.parametrize("precond", ["one-sided", "factorwise", "product"])
def test_fro_rule_sets_factor_frobenius_norm(precond):
    lr = 1e-2
    for step in _steps(precond, True, lr=lr):
        for dA, dB in step:
            torch.testing.assert_close(dA.norm(), torch.tensor(lr), rtol=1e-4, atol=0)
            torch.testing.assert_close(dB.norm(), torch.tensor(lr), rtol=1e-4, atol=0)


@pytest.mark.parametrize("precond", ["one-sided", "factorwise"])
def test_fro_rule_keeps_direction_at_step_one(precond):
    fro = _steps(precond, True, n_steps=1)[0]
    spec = _steps(precond, False, n_steps=1)[0]
    for (fA, fB), (sA, sB) in zip(fro, spec):
        torch.testing.assert_close(fA / fA.norm(), sA / sA.norm(), rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(fB / fB.norm(), sB / sB.norm(), rtol=1e-4, atol=1e-6)
    # and the magnitudes genuinely differ from the spectral rule
    assert any(abs(fA.norm() - sA.norm()) > 1e-4 for (fA, _), (sA, _) in zip(fro, spec))


def test_fro_rule_rejects_other_magnitude_ablations():
    model = _Model()
    for kw in ({"cw_solved_rho": True}, {"cw_no_radius": True}):
        with pytest.raises(ValueError):
            CurvatureWhitenLoRA(model, use_polar=True, kl_coupled=True, diag_metric=True, soap_v=False,
                                cw_fro_magnitude=True, **kw)
