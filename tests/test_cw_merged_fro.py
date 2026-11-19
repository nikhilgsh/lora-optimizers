"""cw_merged_fro: CurvatureWhitenLoRA's magnitude rule replaced by the merged Frobenius rule (optim.merged_fro_step):
unit-Frobenius directions, one per-pair s with ||scale (B dA + dB A)||_F = lr. Off: bitwise unchanged. CPU, tiny."""
import pytest
import torch
import torch.nn as nn

from lora_playground.optim import CurvatureWhitenLoRA, merged_fro_step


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


def _opt(model, **kw):
    return CurvatureWhitenLoRA(
        model, lr=1e-2, use_polar=True, kl_coupled=True, diag_metric=True, soap_v=False, cw_nesterov=True,
        delta=1e-4, precond_method="gram_ns", polar_method="polar_express", **kw)


def _steps(n_steps=3, zero_b=False, **kw):
    torch.manual_seed(0)
    model = _Model()
    if zero_b:
        for mod in (model.l1, model.l2):
            mod.lora_B["default"].weight.data.zero_()
    opt = _opt(model, **kw)
    g = torch.Generator().manual_seed(1)
    out = []
    for _ in range(n_steps):
        pre = [(A.detach().clone(), B.detach().clone()) for A, B in opt.pairs]
        for A, B in opt.pairs:
            A.grad = torch.randn(A.shape, generator=g)
            B.grad = torch.randn(B.shape, generator=g)
        opt.step()
        out.append([(A0, B0, A.detach() - A0, B.detach() - B0) for (A, B), (A0, B0) in zip(opt.pairs, pre)])
    return out, opt


def test_off_is_unchanged():
    base, _ = _steps()
    off, _ = _steps(cw_merged_fro=False)
    for sb, so in zip(base, off):
        for (_, _, a1, b1), (_, _, a2, b2) in zip(sb, so):
            assert torch.equal(a1, a2) and torch.equal(b1, b2)


@pytest.mark.parametrize("zero_b,scale", [(False, 1.0), (True, 1.0), (False, 2.0)])
def test_on_sets_merged_norm(zero_b, scale):
    """||scale (B dA + dB A)||_F = lr at every step (B = 0 start included: the update is dB A alone)."""
    lr = 1e-2
    steps, opt = _steps(zero_b=zero_b, cw_merged_fro=True, cw_merged_lora_scale=scale)
    for step in steps:
        for A0, B0, dA, dB in step:
            m = scale * (B0 @ dA + dB @ A0)
            torch.testing.assert_close(m.norm(), torch.tensor(lr), rtol=1e-5, atol=0)
            # unit-Frobenius directions: ||dA|| / ||dB|| = 1 (no LoRA+ multiplier)
            torch.testing.assert_close(dA.norm(), dB.norm(), rtol=1e-5, atol=0)
    assert float(opt.merged_fro_floor_hits.sum()) == 0
    if zero_b:
        A0, B0, dA, dB = steps[0][0]
        assert float(B0.abs().max()) == 0 and float(dB.norm()) > 0


def test_gram_norm_matches_dense_and_floor_binds_on_cancellation():
    torch.manual_seed(0)
    A, B = torch.randn(3, 4, 32), torch.randn(3, 16, 4)
    WA, WB = torch.randn(3, 4, 32), torch.randn(3, 16, 4)
    dA, dB, s, hit = merged_fro_step(A, B, WA, WB, 0.5, scale=1.5)
    dense = 1.5 * (B @ dA + dB @ A)
    torch.testing.assert_close(torch.linalg.vector_norm(dense, dim=(-2, -1)), torch.full((3,), 0.5), rtol=1e-5, atol=0)
    assert not bool(hit.any())
    # exact cancellation: A = [I_4 | 0], WA supported on the first 4 columns, B scaled so ||B dA||_F = 1 and
    # WB = -(B dA)[:, :, :4]; then dB = WB (unit norm already) and dB A = -B dA, so the merged update is 0
    A = torch.eye(4, 8).unsqueeze(0)
    WA = torch.zeros(1, 4, 8)
    WA[..., :4] = torch.randn(1, 4, 4)
    dA_u = WA / WA.norm()
    B = torch.randn(1, 6, 4)
    B = B / (B @ dA_u).norm()
    WB = -(B @ dA_u)[..., :4]
    _, _, s, hit = merged_fro_step(A, B, WA, WB, 1.0)
    assert bool(hit.all()) and torch.isfinite(s).all()


@pytest.mark.parametrize("kw", [{"cw_fro_magnitude": True}, {"cw_unpinned": True}, {"cw_solved_rho": True},
                                {"cw_no_radius": True}])
def test_rejects_other_magnitude_rules(kw):
    with pytest.raises(ValueError):
        _opt(_Model(), cw_merged_fro=True, **kw)
