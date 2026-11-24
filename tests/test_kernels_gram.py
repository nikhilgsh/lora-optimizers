"""lora_playground.kernels.gram (cw_lowp_gemms fold_zfree): the tf32x3 Gram-with-correction and batched product equal
an fp64 reference to ~fp32 accuracy, also under cancellation and on strided (B side) views; fold_expand's y-only mode
equals the y of the two-output call (CUDA, only where Triton's tl.dot compiles)."""
import pytest
import torch

from lora_playground.kernels import triton_dot_ok
from lora_playground.kernels.fold_expand import fold_expand, fold_expand_left
from lora_playground.kernels.gram import bmm, gram_corr, gram_corr_ref

gpu = pytest.mark.skipif(not (torch.cuda.is_available() and triton_dot_ok()),
                         reason="needs a GPU whose Triton tl.dot compiles")


def _rel(a, b):
    return ((a.double() - b.double()).flatten(1).norm(dim=1) / b.double().flatten(1).norm(dim=1)).max().item()


@gpu
@pytest.mark.parametrize("d,left", [(1000, False), (2048, True), (512, False)])
def test_gram_corr_matches_fp64_under_cancellation(d, left):
    g = torch.Generator(device="cuda").manual_seed(0)
    n, r, k = 3, 128, 64
    a = torch.randn((n, d, r) if left else (n, r, d), device="cuda", generator=g)
    X = a.transpose(-2, -1) if left else a
    U = torch.linalg.qr(torch.randn(n, d, k, device="cuda", generator=g, dtype=torch.float64))[0].float()
    P = (X.double() @ U.double()).float()
    C2 = -0.95 * torch.eye(k, device="cuda")                # a aᵀ - 0.95 P Pᵀ: the correction cancels part of it
    G = gram_corr(X, P @ C2, P)
    ref = gram_corr_ref(X, P @ C2, P)
    assert _rel(G, ref) < 2e-5, _rel(G, ref)
    assert torch.equal(G[:, :64, 64:], G[:, 64:, :64].transpose(-2, -1))     # off-diagonal tiles: mirrored
    assert _rel(G, G.transpose(-2, -1)) < 1e-6                                # diagonal tiles: to rounding
    assert _rel(gram_corr(X), gram_corr_ref(X)) < 2e-6


@gpu
@pytest.mark.parametrize("left", [False, True])
def test_bmm_matches_fp64(left):
    g = torch.Generator(device="cuda").manual_seed(1)
    n, r, d = 3, 128, 1000
    Q = torch.randn(n, r, r, device="cuda", generator=g)
    X = torch.randn((n, d, r) if left else (n, r, d), device="cuda", generator=g)
    X = X.transpose(-2, -1) if left else X
    assert _rel(bmm(Q, X), Q.double() @ X.double()) < 2e-6


@gpu
def test_fold_expand_y_only_is_the_y_output():
    g = torch.Generator(device="cuda").manual_seed(2)
    n, r, d, k = 2, 128, 1000, 128
    U = (torch.randn(n, d, k, device="cuda", generator=g) / k ** 0.5).half()
    for left in (False, True):
        a = torch.randn((n, d, r) if left else (n, r, d), device="cuda", generator=g)
        M = (torch.randn((n, k, r) if left else (n, r, k), device="cuda", generator=g) * 0.3).half()
        s = torch.exp2(torch.randint(-3, 4, (n, 1, r) if left else (n, r, 1), device="cuda", generator=g).float())
        f = fold_expand_left if left else fold_expand
        _, y2 = f(a, M, s, M, s, U)
        z, y1 = f(a, None, None, M, s, U)
        assert z is None and torch.equal(y1, y2)
