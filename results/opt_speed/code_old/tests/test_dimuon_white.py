"""CPU checks of DimuonWhiten (lora_playground/dimuon_white.py): the merged step has Frobenius norm ~lr with the two
first-order terms balanced, the whitened B.dA term is flatter than DiMuon's, and B = 0 steps only the dB.A term."""
import math

import torch

from lora_playground.dimuon_white import DimuonWhiten, _ns_isqrt


def _srank(M):
    s = torch.linalg.svdvals(M)
    return (s.square().sum() / s[0].square()).item()


def _pair(d_out=96, d_in=80, r=16, corr=0.3, seed=0):
    g = torch.Generator().manual_seed(seed)
    shared = torch.randn(d_out, 1, generator=g)
    B = torch.randn(d_out, r, generator=g) + corr * math.sqrt(r) * shared   # correlated columns, uneven spectrum
    A = torch.randn(r, d_in, generator=g)
    A, B = A.requires_grad_(), B.requires_grad_()
    A.grad, B.grad = torch.randn(r, d_in, generator=g), torch.randn(d_out, r, generator=g)
    return A, B


def test_merged_step_norm_and_balance():
    A, B = _pair()
    A0, B0 = A.detach().clone(), B.detach().clone()
    opt = DimuonWhiten([(A, B)], lr=0.05, precision="fp32")
    opt.step()
    dA, dB = A.detach() - A0, B.detach() - B0
    tA, tB = (B0 @ dA).norm().item(), (dB @ A0).norm().item()
    assert abs(tA - tB) < 1e-4                                       # balanced terms
    assert abs((B0 @ dA + dB @ A0).norm().item() - 0.05) < 1e-4      # first-order merged step has norm lr


def test_whitening_flattens_B_term():
    A, B = _pair(corr=0.5)
    W = _ns_isqrt((B.T @ B).detach())
    D = torch.linalg.qr(torch.randn(80, 16))[0].T          # flat r x d_in direction, like a polar step
    assert _srank(B.detach() @ W @ D) > 1.3 * _srank(B.detach() @ D)


def test_whitening_weights_nonnegative():
    A, B = _pair(corr=2.0)                                  # top eigenvalue far above the mean
    G = (B.T @ B).detach()
    ev, V = torch.linalg.eigh(G)
    w = torch.diagonal(V.T @ _ns_isqrt(G) @ V)
    assert bool((w > -1e-6).all())


def test_zero_B_steps_only_B():
    A, B = _pair()
    with torch.no_grad():
        B.zero_()
    A0 = A.detach().clone()
    opt = DimuonWhiten([(A, B)], lr=0.05, precision="fp32")
    opt.step()
    assert torch.equal(A.detach(), A0)
    assert abs((B.detach() @ A0).norm().item() - 0.05) < 1e-4
