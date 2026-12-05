"""GPU checks of the v2 fused DiMuon passes (kernels/dimuon_fused.py: dimuon_gram2, dimuon_out2): the Triton kernels
against their torch implementations, wide and tall, with a large side that is not a multiple of the tile widths."""
import pytest
import torch

from lora_playground.kernels import dimuon_fused as df

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _case(n, p, q, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    M = (torch.randn(n, p, q, device="cuda", generator=g) * 1e-3).to(torch.bfloat16)
    G = torch.randn(n, p, q, device="cuda", generator=g) * 1e-3
    gs = torch.tensor(0.7, device="cuda")
    s = M.float().square()
    left = (s.sum(-1) / s.sum(-1).amax(-1, keepdim=True) + 0.1) ** -0.25
    right = (s.sum(-2) / s.sum(-2).amax(-1, keepdim=True) + 0.1) ** -0.25
    tall = p > q
    s_r, s_d = (right, left) if tall else (left, right)
    sc = df.v2_scale(s.sum(-1), left, right)
    return M, G, gs, s_r, s_d, sc


@cuda
@pytest.mark.parametrize("shape", [(3, 128, 320), (3, 320, 128), (2, 256, 2048), (2, 2048, 256), (2, 64, 200)])
def test_gram2_kernel_matches_torch(shape):
    M, G, gs, s_r, s_d, sc = _case(*shape)
    M0 = M.clone()
    C, CW = df._gram2_impl(M, G, gs, s_r, s_d, sc, 0.95, True)
    assert torch.equal(M, M0)                       # pass 1 reads M only
    Ct, CWt = df._gram2_impl(M, G, gs, s_r, s_d, sc, 0.95, False)
    for a, b in ((C, Ct), (CW, CWt)):
        err = ((a - b).norm(dim=(-2, -1)) / b.norm(dim=(-2, -1))).max().item()
        assert err < 1e-5, err


@cuda
@pytest.mark.parametrize("shape", [(3, 128, 320), (3, 320, 128), (2, 256, 2048), (2, 2048, 256), (2, 64, 200)])
def test_out2_kernel_matches_torch(shape):
    M, G, gs, s_r, s_d, sc = _case(*shape)
    n, r = s_r.shape
    g = torch.Generator(device="cuda").manual_seed(1)
    A = (torch.randn(n, r, r, device="cuda", generator=g) * 100).to(torch.float16)
    coef = torch.tensor([-1e-3, 2e-3, 3e-4][:n], device="cuda")
    P = torch.randn(shape, device="cuda", generator=g)
    Mk, Mt, Pk, Pt = M.clone(), M.clone(), P.clone(), P.clone()
    erk, eck = df._out2_impl(Mk, G, gs, s_r, s_d, sc, A, coef, Pk, 0.95, True)
    ert, ect = df._out2_impl(Mt, G, gs, s_r, s_d, sc, A, coef, Pt, 0.95, False)
    assert (Mk.float() - Mt.float()).abs().max().item() <= 2 ** -7 * Mt.float().abs().max().item()
    assert (Mk != Mt).float().mean().item() < 1e-3
    upd = ((Pk - P) - (Pt - P)).norm() / (Pt - P).norm()
    assert upd.item() < 1e-5, upd.item()
    for a, b in ((erk, ert), (eck, ect)):
        assert a.shape == b.shape
        assert ((a - b).abs().max() / b.abs().max()).item() < 1e-4      # a 1-ulp bf16 M differs (FMA)


@cuda
@pytest.mark.parametrize("r", [64, 256])
def test_update_norm_h2_close_to_fp64(r):
    """update_norm h2 (Q W by kernels.gram.bmm_h2, Q fp16 with max in [2^14, 2^15) as v2_apply_factor makes it):
    the norm within fp32 rounding of fp64, as the TF32 head / residual default."""
    g = torch.Generator(device="cuda").manual_seed(5)
    n, d = 3, 700
    X1 = torch.randn(n, r, d, device="cuda", generator=g) * torch.logspace(-2, 1, r, device="cuda").view(1, -1, 1)
    w = torch.rand(n, d, device="cuda", generator=g) + 0.1
    W = (X1 * w.unsqueeze(1)) @ X1.transpose(-2, -1)
    A, _ = df.v2_apply_factor(torch.randn(n, r, r, device="cuda", generator=g))
    s_r = torch.rand(n, r, device="cuda", generator=g) + 0.5
    want = ((A.double() @ W.double() * A.double()).sum(-1) * s_r.double().square()).sum(-1).sqrt()
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        e0 = ((df.update_norm(A, W, s_r) - want).abs() / want).max().item()
        eh = ((df.update_norm(A, W, s_r, h2=True) - want).abs() / want).max().item()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    assert eh < 1e-5 and eh < 2 * e0 + 1e-6, (eh, e0)
    with pytest.raises(ValueError, match="fp16"):
        df.update_norm(A.float(), W, s_r, h2=True)
