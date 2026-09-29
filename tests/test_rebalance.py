"""cw_rebalance_every — gauge rebalancing of the LoRA factorization.

Covers (1) utils.balance_lora_pair: B'A' = BA, B'ᵀB' = A'A'ᵀ, and transported
momenta equal the factor-gradient EMAs recomputed in the new gauge; the
rank-deficient (B = 0) pair is left untouched; (2) CurvatureWhitenLoRA: K = 0 is
bit-identical to the flag being absent, a rebalance step leaves BA as the plain
step leaves it, and the guards reject unsupported paths. CPU, tiny, deterministic.
"""
import pytest
import torch
import torch.nn as nn

from lora_playground.optim import CurvatureWhitenLoRA
from lora_playground.utils import balance_lora_pair


def _pair(seed, r=6, d_in=20, d_out=14):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(r, d_in, generator=g) * torch.logspace(0, 1, r).unsqueeze(1)
    B = torch.randn(d_out, r, generator=g) * 0.1
    G = torch.randn(d_out, d_in, generator=g)
    return A, B, G


def test_balance_preserves_product_and_balances():
    A, B, G = _pair(0)
    BA = B @ A
    out = balance_lora_pair(A, B)
    assert out["balanced"] and out["rel_err_BA"] < 1e-6
    assert torch.allclose(B @ A, BA, rtol=1e-5, atol=1e-6)
    assert torch.allclose(B.T @ B, A @ A.T, rtol=1e-4, atol=1e-5)


def test_momentum_transport_matches_new_gauge_gradients():
    # m_A = Bᵀ G and m_B = G Aᵀ are factor gradients; after the transport they
    # must equal the same gradients formed with the new factors.
    A, B, G = _pair(1)
    m_A, m_B = B.T @ G, G @ A.T
    balance_lora_pair(A, B, m_A, m_B)
    assert torch.allclose(m_A, B.T @ G, rtol=1e-4, atol=1e-5)
    assert torch.allclose(m_B, G @ A.T, rtol=1e-4, atol=1e-5)


def test_rank_deficient_pair_untouched():
    A, B, _ = _pair(2)
    B.zero_()
    A0 = A.clone()
    out = balance_lora_pair(A, B)
    assert not out["balanced"]
    assert torch.equal(A, A0) and torch.equal(B, torch.zeros_like(B))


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
        model, lr=1e-2, use_polar=True, kl_coupled=True, diag_metric=True,
        soap_v=False, cw_nesterov=True, delta=1e-4, precond_method="gram_ns", **kw)


def _run(n_steps, **kw):
    torch.manual_seed(0)
    model = _Model()
    for mod in (model.l1, model.l2):
        mod.lora_B["default"].weight.data.zero_()
    opt = _opt(model, **kw)
    g = torch.Generator().manual_seed(1)
    prods = []
    for _ in range(n_steps):
        for A, B in opt.pairs:
            A.grad = torch.randn(A.shape, generator=g)
            B.grad = torch.randn(B.shape, generator=g)
        opt.step()
        prods.append([(B.detach() @ A.detach()).clone() for A, B in opt.pairs])
    return opt, prods


def test_k0_bit_identical():
    _, p_off = _run(6)
    _, p_zero = _run(6, cw_rebalance_every=0)
    for a, b in zip(p_off, p_zero):
        for x, y in zip(a, b):
            assert torch.equal(x, y)


def test_rebalance_step_preserves_merged_update():
    # Up to the first rebalance the two runs are identical; the rebalance happens
    # after that step's update, so BA at that step must agree, and the factors
    # must be balanced.
    K = 3
    _, p_plain = _run(K)
    opt, p_rb = _run(K, cw_rebalance_every=K)
    for x, y in zip(p_plain[-1], p_rb[-1]):
        assert torch.allclose(x, y, rtol=1e-5, atol=1e-6)
    assert opt._last_rebalance["step"] == K
    assert opt._last_rebalance["n_balanced"] == len(opt.pairs)
    for A, B in opt.pairs:
        assert torch.allclose(B.T @ B, A @ A.T, rtol=1e-3, atol=1e-5)


def test_guards():
    with pytest.raises(ValueError):
        _opt(_Model(), cw_rebalance_every=-1)
    with pytest.raises(ValueError, match="precond_method"):
        CurvatureWhitenLoRA(_Model(), lr=1e-2, use_polar=True, kl_coupled=True,
                            diag_metric=True, soap_v=False, precond_method="eigh",
                            cw_rebalance_every=5)
