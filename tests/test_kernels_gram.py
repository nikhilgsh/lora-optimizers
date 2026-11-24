"""lora_playground.kernels.gram (cw_lowp_gemms fold_zfree): the tf32x3 Gram-with-correction and batched product equal
an fp64 reference to ~fp32 accuracy, also under cancellation and on strided (B side) views; fold_expand's y-only mode
equals the y of the two-output call (CUDA, only where Triton's tl.dot compiles)."""
import pytest
import torch

from lora_playground.kernels import triton_dot_ok
from lora_playground.kernels.fold_expand import fold_expand, fold_expand_left
from lora_playground.kernels.gram import bmm, bmm_h2, bmm_h2_ref, gram_corr, gram_corr_ref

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


def _restart_operands(n=3, r=128, scale=1e-4, seed=3, dev="cuda"):
    """msign's r-space restart operands: Q_r fp16 (entries up to ~1e2) and a Gram G0 (condition ~1e6) at `scale`."""
    g = torch.Generator(device=dev).manual_seed(seed)
    U = torch.linalg.qr(torch.randn(n, r, r, device=dev, generator=g, dtype=torch.float64))[0]
    G0 = ((U * torch.logspace(0, -6, r, device=dev, dtype=torch.float64)) @ U.transpose(-2, -1) * scale).float()
    R = G0 / G0.diagonal(dim1=-2, dim2=-1).sum(-1).view(-1, 1, 1)
    Q = (8.0 * torch.eye(r, device=dev) - 20.0 * R + 15.0 * R @ R).half()
    return Q, G0


@gpu
@pytest.mark.parametrize("scale", [1e-12, 1e-4, 1e6])
def test_bmm_h2_restart_matches_fp64_as_tf32x3(scale):
    """The restart Q_r G0 Q_rᵀ by two bmm_h2 products (fp32 operand split: right, then left) is as close to fp64 as
    the tf32x3 pair, over operand scales far outside fp16's range (the per-tile power-of-two scales)."""
    Q, G0 = _restart_operands(scale=scale)
    ref = (Q.double() @ G0.double()) @ Q.double().transpose(-2, -1)
    e3 = _rel(bmm(bmm(Q, G0), Q.transpose(-2, -1)), ref)
    eh = _rel(bmm_h2(bmm_h2(Q, G0), Q.transpose(-2, -1)), ref)
    assert eh < 2e-6 and eh < 3 * e3 + 1e-7, (eh, e3)


@gpu
@pytest.mark.parametrize("split_a", [False, True])
def test_bmm_h2_matches_ref_and_fp64(split_a):
    """bmm_h2 equals its torch reference to fp32 summation order and fp64 to ~fp32, ragged K and N (masks), strided
    fp16 operand, a zero matrix in the batch."""
    g = torch.Generator(device="cuda").manual_seed(4)
    n, m, k, d = 3, 128, 200, 300
    F = (torch.randn(n, d, k, device="cuda", generator=g) * 50).half()
    T = torch.randn(n, m, k, device="cuda", generator=g) * torch.logspace(-3, 3, k, device="cuda")
    T[1] = 0
    if split_a:
        A, X = T, F.transpose(-2, -1)                     # (n, m, k) fp32 times strided (n, k, d) fp16
    else:                                                 # strided (n, m, k) fp16 times (n, k, d) fp32
        A = (torch.randn(n, k, m, device="cuda", generator=g) * 50).half().transpose(-2, -1)
        X = torch.randn(n, k, d, device="cuda", generator=g) * torch.logspace(-3, 3, d, device="cuda")
        X[1] = 0
    O = bmm_h2(A, X)
    assert O.dtype == torch.float32 and O.shape == (n, m, X.shape[-1])
    assert torch.equal(O[1], torch.zeros_like(O[1]))
    keep = [0, 2]
    ref64 = A.double() @ X.double()
    assert _rel(O[keep], ref64[keep]) < 2e-6
    assert _rel(O[keep], bmm_h2_ref(A, X)[keep]) < 1e-6
    with pytest.raises(ValueError, match="exactly one"):
        bmm_h2(A.float(), X.float())


def test_bmm_h2_ref_cpu_close_to_fp64():
    """The torch reference (CPU, the CPU tests' path) is ~fp32 on the restart operands."""
    Q, G0 = _restart_operands(n=2, r=64, dev="cpu")
    ref = (Q.double() @ G0.double()) @ Q.double().transpose(-2, -1)
    assert _rel(bmm_h2_ref(bmm_h2_ref(Q, G0), Q.transpose(-2, -1)), ref) < 2e-6
