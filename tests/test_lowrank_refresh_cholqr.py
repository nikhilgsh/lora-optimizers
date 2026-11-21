"""Nystrom refresh basis (LowRankCurvatureWhitenLoRA._refresh_members): Cholesky-QR of the Nystrom
factor F (default, lowrank_refresh_basis="cholqr") against the original thin SVD through eigh(FᵀF)
("eigh"). Same math: the refreshed U, K must agree to fp32 rounding, up to sign and rotation within
degenerate eigenvalues (compared through U diag(K) Uᵀ and the projector U Uᵀ); the refresh computes in fp32 for fp32 and
fp64 factors alike."""
import pytest
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR

PROD = dict(betas=(0.9, 0.999), delta=1e-4, curvature_beta=0.99, ns_steps=8,
            polar_method="polar_express", cw_picard_iters=1, cw_nesterov=True,
            precond_method="gram_ns", higham_iters=8, kl_coupled=True, soap_v=False,
            diag_metric=True, use_polar=True)


class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = Lora(64, 48, 6)
        self.l2 = Lora(48, 64, 6)
        self.l3 = Lora(64, 48, 6)


def _opt(dtype, state, precond, steps=12):
    torch.manual_seed(0)
    m = Tiny().to(dtype)
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    opt = LR(m, lr=1e-2, **PROD, lowrank_rank=6, lowrank_oversample=8, lowrank_refresh_every=10 ** 9,
             lowrank_state=state, precond=precond)
    for t in range(1, steps + 1):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g).to(dtype) * (1 + torch.arange(p.shape[-1]) % 5).to(dtype)
        opt.step()
    return opt


def _UK(opt, gkey, side):
    s = opt._lr_store[(gkey, side)]
    U = opt._U(s).double()
    K = s["K"].double()
    return U, K


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-5), (torch.float32, 1e-5)])   # the refresh runs in fp32 either way
@pytest.mark.parametrize("precond", ["one-sided", "product"])
def test_cholqr_refresh_matches_eigh(dtype, tol, precond):
    oe, oc = _opt(dtype, "fp32", precond), _opt(dtype, "fp32", precond)   # identical (deterministic)
    base = oc
    oe.lowrank_refresh_basis = "eigh"
    oc.lowrank_refresh_basis = "cholqr"
    oe._lr_cache = {}; oc._lr_cache = {}
    oe._lowrank_refresh(force=True)
    oc._lowrank_refresh(force=True)
    n = 0
    for (gkey, side) in base._lr_store:
        Ue, Ke = _UK(oe, gkey, side)
        Uc, Kc = _UK(oc, gkey, side)
        torch.testing.assert_close(Kc.sort(-1).values, Ke.sort(-1).values, rtol=tol, atol=tol)
        Me = (Ue * Ke.unsqueeze(1)) @ Ue.transpose(-2, -1)
        Mc = (Uc * Kc.unsqueeze(1)) @ Uc.transpose(-2, -1)
        torch.testing.assert_close(Mc, Me, rtol=tol, atol=tol * Me.abs().amax().item())
        Pe, Pc = Ue @ Ue.transpose(-2, -1), Uc @ Uc.transpose(-2, -1)
        torch.testing.assert_close(Pc, Pe, rtol=tol, atol=tol)
        n += 1
    assert n == 4


def test_cholqr_compact_state_refresh_is_close():
    # production layout (int8 U, bf16 sketch): the stored U differs by at most an int8 rounding step
    oe, oc = _opt(torch.float32, "compact", "one-sided"), _opt(torch.float32, "compact", "one-sided")
    base = oc
    oe.lowrank_refresh_basis = "eigh"
    oe._lr_cache = {}; oc._lr_cache = {}
    oe._lowrank_refresh(force=True)
    oc._lowrank_refresh(force=True)
    for (gkey, side) in base._lr_store:
        Ue, Ke = _UK(oe, gkey, side)
        Uc, Kc = _UK(oc, gkey, side)
        torch.testing.assert_close(Kc.sort(-1).values, Ke.sort(-1).values, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(Uc @ Uc.transpose(-2, -1), Ue @ Ue.transpose(-2, -1), rtol=0, atol=2e-2)


def test_basis_option_validated():
    with pytest.raises(ValueError):
        LR(Tiny(), lr=1e-2, **PROD, lowrank_rank=2, lowrank_refresh_basis="svd")
