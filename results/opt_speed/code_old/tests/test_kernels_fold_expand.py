"""lora_playground.kernels.fold_expand: the fused fold expansion (A side, B side) equals its eager reference (CUDA,
only where Triton's tl.dot compiles on the GPU); cw_lowp_gemms 'fold_fused' is refused without 'fold_fp16' and, where
the kernel cannot run (CPU here), leaves the step bitwise the unfused fold_fp16 step."""
import pytest
import torch

from lora_playground.kernels import triton_dot_ok
from lora_playground.kernels.fold_expand import (fold_expand, fold_expand_left, fold_expand_left_ref,
                                                fold_expand_ref)
from tests.test_fold_mfro_state import _opt, _run

gpu = pytest.mark.skipif(not (torch.cuda.is_available() and triton_dot_ok()),
                         reason="needs a GPU whose Triton tl.dot compiles")


def _inputs(n, r, d, k, left, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn((n, d, r) if left else (n, r, d), device="cuda", generator=g)
    M = (torch.randn((n, k, 2 * r) if left else (n, 2 * r, k), device="cuda", generator=g) * 0.3).half()
    s = torch.exp2(torch.randint(-3, 4, (n, 1, 2 * r) if left else (n, 2 * r, 1), device="cuda", generator=g).float())
    U = (torch.randn(n, d, k, device="cuda", generator=g) / k ** 0.5).half()
    if left:
        return a, M[..., :r], s[..., :r], M[..., r:], s[..., r:], U
    return a, M[:, :r], s[:, :r], M[:, r:], s[:, r:], U


@gpu
@pytest.mark.parametrize("d", [512, 1000, 2048])         # 1000: a ragged last tile
def test_fold_expand_matches_reference(d):
    for left, f, ref in ((False, fold_expand, fold_expand_ref), (True, fold_expand_left, fold_expand_left_ref)):
        args = _inputs(3, 128, d, 128, left)
        for o, r in zip(f(*args), ref(*args)):
            assert ((o - r).norm() / r.norm()).item() < 1e-3


def test_fold_fused_needs_fold_fp16():
    with pytest.raises(ValueError, match="fold_fused"):
        _opt(cw_fold_apply=True, cw_lowp_gemms="fold_fused")


def test_fold_fused_without_kernel_is_the_unfused_step():
    m0, o0 = _run({"cw_fold_apply": True, "cw_lowp_gemms": "fold_fp16"})
    m1, o1 = _run({"cw_fold_apply": True, "cw_lowp_gemms": "fold_fp16,fold_fused"})
    assert not o1._fold_fused                                # CPU: the kernel does not apply
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)
