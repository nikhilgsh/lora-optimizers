"""lora_playground.kernels.fold_2pass (cw_lowp_gemms fold_2pass): pass 1 (a aᵀ and P = a U in one kernel, tf32x3)
equals fp64 to ~fp32 accuracy, A orientation and the B side's strided aᵀ view; pass 2 (Q a + (Q V) Uᵀ with a column
scale, tf32x3 + fp16) equals the fold_zfree arithmetic (`pass2_ref`, fp32 Q y with y's fp16 expansion) to the fp16
expansion's rounding, and writes the B side as (n, d, r) (CUDA, only where Triton's tl.dot compiles)."""
import pytest
import torch

from lora_playground.kernels import triton_dot_ok
from lora_playground.kernels.fold_2pass import pass1, pass2, pass2_ref

gpu = pytest.mark.skipif(not (torch.cuda.is_available() and triton_dot_ok()),
                         reason="needs a GPU whose Triton tl.dot compiles")


def _rel(a, b):
    return ((a.double() - b.double()).flatten(1).norm(dim=1) / b.double().flatten(1).norm(dim=1)).max().item()


@gpu
@pytest.mark.parametrize("d,left", [(1000, False), (2048, True), (3072, False)])
def test_pass1_matches_fp64(d, left):
    g = torch.Generator(device="cuda").manual_seed(0)
    n, r, k = 3, 256, 256
    a = torch.randn((n, d, r) if left else (n, r, d), device="cuda", generator=g)
    X = a.transpose(-2, -1) if left else a
    U = torch.linalg.qr(torch.randn(n, d, k, device="cuda", generator=g, dtype=torch.float64))[0].float()
    G, P = pass1(X, U, kernel=True)
    assert _rel(G, X.double() @ X.double().transpose(-2, -1)) < 2e-6
    assert _rel(P, X.double() @ U.double()) < 2e-6
    assert torch.equal(G[:, :64, 64:], G[:, 64:, :64].transpose(-2, -1))


@gpu
@pytest.mark.parametrize("d,left", [(1000, False), (2048, True), (3072, False), (8192, True)])
def test_pass2_matches_zfree_arithmetic(d, left):
    torch.backends.cuda.matmul.allow_tf32 = False
    g = torch.Generator(device="cuda").manual_seed(1)
    n, r, k = 3, 256, 256
    a = torch.randn((n, d, r) if left else (n, r, d), device="cuda", generator=g)
    X = a.transpose(-2, -1) if left else a
    U = torch.linalg.qr(torch.randn(n, d, k, device="cuda", generator=g))[0]
    V = (X @ U) @ (-0.6 * torch.eye(k, device="cuda"))
    Q = torch.randn(n, r, r, device="cuda", generator=g) / r ** 0.5
    cs = torch.rand(n, d, device="cuda", generator=g) + 0.5
    out = pass2(Q, X, V, U.half(), colscale=cs, kernel=True, left=left)
    ref = pass2_ref(Q.double(), X.double(), V, U.half(), cs.double().unsqueeze(1))   # fp32 rounding out of the ref
    if left:
        assert out.shape == (n, d, r) and out.is_contiguous()
        ref = ref.transpose(-2, -1)
    assert _rel(out, ref) < 3e-3, _rel(out, ref)          # tf32x3 Q a and the fp16 k-sized term
    noscale = pass2(Q, X, V, U.half(), kernel=True, left=left)
    cs_b = cs.unsqueeze(-1) if left else cs.unsqueeze(1)
    torch.testing.assert_close(noscale * cs_b, out, rtol=1e-6, atol=1e-6)


@gpu
@pytest.mark.parametrize("split,left", [(2, False), (3, True), (4, False)])
def test_pass1_split_matches_unsplit(split, left):
    """split-d (cw_step_fuse mgram_split): the summed slice partials equal the unsplit kernel to TF32 summation-order
    rounding and both equal fp64 to TF32 accuracy; d not a multiple of the slice (ragged last slice)."""
    g = torch.Generator(device="cuda").manual_seed(2)
    n, r, d = 3, 256, 3000
    a = torch.randn((n, d, r) if left else (n, r, d), device="cuda", generator=g)
    X = a.transpose(-2, -1) if left else a
    U = torch.randn(n, d, r, device="cuda", generator=g)
    G1, P1 = pass1(X, U, kernel=True, precision="tf32", BM=128, num_warps=8)
    G2, P2 = pass1(X, U, kernel=True, precision="tf32", BM=128, num_warps=8, split=split)
    assert G2.shape == G1.shape and P2.shape == P1.shape
    assert _rel(G2, G1) < 2e-3 and _rel(P2, P1) < 2e-3
    assert _rel(G2, X.double() @ X.double().transpose(-2, -1)) < 2e-3
    assert _rel(P2, X.double() @ U.double()) < 2e-3


@gpu
@pytest.mark.parametrize("d,left,split", [(1000, False, 1), (2048, True, 1), (8192, True, 1), (3000, False, 3),
                                          (3000, True, 2)])
def test_pass1_rowmax_same_products(d, left, split):
    """cw_lowp_gemms fold_x1: pass 1 with rowmax gives the same G0, P bit for bit, M[i] = max_j |X[i, j]| exactly
    (split-d too: per-slice maxima reduced with max), and leaves X unchanged; left takes the (n, d, r) tensor
    itself."""
    g = torch.Generator(device="cuda").manual_seed(2)
    n, r, k = 3, 256, 256
    a = torch.randn((n, d, r) if left else (n, r, d), device="cuda", generator=g)
    X = a.transpose(-2, -1) if left else a
    U = torch.linalg.qr(torch.randn(n, d, k, device="cuda", generator=g))[0]
    a0 = a.clone()
    G, P = pass1(X, U, kernel=True, split=split)
    G1, P1, M = pass1(a, U, kernel=True, left=left, rowmax=True, split=split)
    assert torch.equal(G, G1) and torch.equal(P, P1)
    assert torch.equal(M, X.abs().amax(-1))
    assert torch.equal(a, a0)
    Gr, Pr, Mr = pass1(a.cpu(), U.cpu(), left=left, rowmax=True)          # the torch reference path
    assert torch.equal(Mr, M.cpu())
