"""lora_playground.kernels.mgram16 (cw_step_fuse mgram16): the fp16-operand Gram pair (X Xᵀ, X U) equals its torch
reference (`pair16_ref`: the same fp16 roundings, fp32 products) to fp32 summation-order rounding, and fp64 to TF32-like
accuracy, for the A orientation and the B side's strided Wᵀ view, split-d included; the power-of-two scales come back
exactly (a scale-only change of the operands moves nothing) (CUDA, only where Triton's tl.dot compiles)."""
import pytest
import torch

from lora_playground.kernels import triton_dot_ok
from lora_playground.kernels.mgram16 import pair16, pair16_ref

gpu = pytest.mark.skipif(not (torch.cuda.is_available() and triton_dot_ok()),
                         reason="needs a GPU whose Triton tl.dot compiles")


def _rel(a, b):
    return ((a.double() - b.double()).flatten(1).norm(dim=1) / b.double().flatten(1).norm(dim=1)).max().item()


def _scale(x, t=8):
    return torch.exp2(t - torch.ceil(torch.log2(x.square().sum((-2, -1)).sqrt())))


def test_pair16_ref_cpu():
    """CPU reference: fp16-rounded operands, products within ~1e-3 of fp64; tiny-magnitude operands (1e-6, below
    fp16's normal range unscaled) are held by the scales."""
    g = torch.Generator().manual_seed(0)
    X = torch.randn(2, 8, 300, generator=g) * 1e-6
    U = torch.randn(2, 300, 4, generator=g) * 1e-3
    G, H = pair16_ref(X, U, _scale(X), _scale(U))
    assert _rel(G, X.double() @ X.double().transpose(-2, -1)) < 2e-3
    assert _rel(H, X.double() @ U.double()) < 2e-3


@gpu
@pytest.mark.parametrize("d,left,split", [(1000, False, 1), (2048, True, 1), (3000, False, 3), (8192, True, 4)])
def test_pair16_kernel(d, left, split):
    g = torch.Generator(device="cuda").manual_seed(1)
    n, r = 3, 256
    w = torch.randn((n, d, r) if left else (n, r, d), device="cuda", generator=g) * 3e-3
    X = w.transpose(-2, -1) if left else w
    U = torch.randn(n, d, r, device="cuda", generator=g) * 0.02
    sx, su = _scale(X), _scale(U)
    G, H = pair16(X, U, sx, su, kernel=True, split=split)
    Xh = (X * sx.view(-1, 1, 1)).half().double() / sx.view(-1, 1, 1).double()     # the kernel's fp16 operands, fp64
    Uh = (U * su.view(-1, 1, 1)).half().double() / su.view(-1, 1, 1).double()
    Gr, Hr = Xh @ Xh.transpose(-2, -1), Xh @ Uh
    assert _rel(G, Gr) < 3e-5 and _rel(H, Hr) < 3e-5             # same roundings; fp32 accumulation only
    assert _rel(G, X.double() @ X.double().transpose(-2, -1)) < 2e-3
    assert _rel(H, X.double() @ U.double()) < 2e-3
    assert torch.allclose(G, G.transpose(-2, -1))
    G2, H2 = pair16(X * 2.0 ** -20, U * 2.0 ** 30, sx * 2.0 ** 20, su * 2.0 ** -30, kernel=True, split=split)
    assert torch.equal(G2 * 2.0 ** 40, G) and torch.equal(H2 * 2.0 ** -10, H)
