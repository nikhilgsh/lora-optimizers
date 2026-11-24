"""lora_playground.kernels.sketch: the batched (deferred) sketch equals the same number of sequential EMA updates
(CPU, reference path), for a full and a partial flush; the fused per-step kernel and the staged kernel equal their
references on the GPU where Triton's tl.dot compiles."""
import pytest
import torch

from lora_playground.kernels import triton_dot_ok
from lora_playground.kernels.sketch import (sketch_flush, sketch_flush_ref, sketch_stage, sketch_stage_ref,
                                           sketch_update, sketch_update_ref)


def _case(dev="cpu", n=2, r=8, d=20, k=4, ell=6, m=4, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    K = torch.linalg.cholesky(torch.eye(r, device=dev) + 0.1 * torch.eye(r, device=dev)).expand(n, r, r)
    U = torch.randn(n, d, k, device=dev, generator=g)
    G = torch.randn(n, d, ell - k, device=dev, generator=g)
    gs = [torch.randn(n, r, d, device=dev, generator=g) for _ in range(m)]
    dws = [torch.rand(n, d, device=dev, generator=g) + 0.5 for _ in range(m)]
    Ny0 = torch.randn(n, d, ell, device=dev, generator=g)
    return K, U, G, gs, dws, Ny0


@pytest.mark.parametrize("j", [4, 2])
def test_batched_equals_sequential(j):
    K, U, G, gs, dws, Ny0 = _case()
    n, r, d = gs[0].shape
    seq = Ny0.clone()
    for g, dw in list(zip(gs, dws))[:j]:          # the staged path rounds g dw to bf16 once: same pieces here
        sketch_update_ref(seq, (g * dw.unsqueeze(1)).to(torch.bfloat16).float(), torch.ones(n, d), K, U, G, 0.9)
    GD = torch.zeros(n, 4 * r, d, dtype=torch.bfloat16)
    Wst = torch.zeros(n, 4 * r, Ny0.shape[-1])
    bat = Ny0.clone()
    for i in range(j):
        sketch_stage(GD, Wst, i, gs[i], dws[i], K, U, G, 0.9)
    sketch_flush(bat, GD, Wst, j, r, 0.9)
    assert ((bat - seq).norm() / seq.norm()).item() < 1e-6


@pytest.mark.skipif(not (torch.cuda.is_available() and triton_dot_ok()), reason="needs a GPU whose tl.dot compiles")
def test_gpu_kernels_match_reference():
    K, U, G, gs, dws, Ny0 = _case("cuda", n=3, r=128, d=1000, k=128, ell=192, m=2)
    n, r, d = gs[0].shape
    a, b = Ny0.clone(), Ny0.clone()
    sketch_update(a, gs[0], dws[0], K, U, G, 0.99)
    sketch_update_ref(b, gs[0], dws[0], K, U, G, 0.99)
    assert ((a - b).norm() / b.norm()).item() < 1e-3
    GD, Wst = torch.zeros(n, 2 * r, d, device="cuda", dtype=torch.bfloat16), torch.zeros(n, 2 * r, 192, device="cuda")
    GDr, Wr = GD.clone(), Wst.clone()
    for i in range(2):
        sketch_stage(GD, Wst, i, gs[i], dws[i], K, U, G, 0.99)
        sketch_stage_ref(GDr, Wr, i, gs[i], dws[i], K, U, G, 0.99)
    a, b = Ny0.clone(), Ny0.clone()
    sketch_flush(a, GD, Wst, 2, r, 0.99)
    sketch_flush_ref(b, GDr, Wr, 2, r, 0.99)
    assert ((a - b).norm() / b.norm()).item() < 1e-3


# ── optimizer integration: cw_lowp_gemms "sketch_batched" ─────────────────────────────────────────────────────

from tests.test_fold_mfro_state import _opt                                    # noqa: E402


def _steps(o, m, t0, t1):
    for t in range(t0, t1):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        o.step()


@pytest.mark.parametrize("nsteps", [4, 2])
def test_batched_sketch_ny_matches_unbatched(nsteps):
    """No refresh in the window (refresh every 50): after nsteps (a full flush at 4, an explicit flush at 2), Ny
    equals the unbatched sketch's up to the bf16 rounding of the staged pieces."""
    kw = dict(cw_fold_apply=True, lowrank_refresh_every=50, lowrank_state="fp32")
    m0, o0 = _opt(**kw)
    m1, o1 = _opt(**kw, cw_lowp_gemms="sketch_batched")
    _steps(o0, m0, 0, nsteps)
    _steps(o1, m1, 0, nsteps)
    o1.before_checkpoint_save()                     # flushes what is staged (none after a full batch)
    assert o1._sk_pending == 0
    for s0, s1 in zip(o0._lr_store.values(), o1._lr_store.values()):
        assert s0["Ny"].abs().max() > 0
        assert ((s1["Ny"] - s0["Ny"]).norm() / s0["Ny"].norm()).item() < 1e-2


def test_batched_sketch_through_refreshes_close():
    """Refresh every 3 steps (a flush before each due refresh, partial batches): parameters stay close to the
    unbatched sketch's over 9 steps."""
    kw = dict(cw_fold_apply=True, lowrank_refresh_every=3, lowrank_state="fp32")
    m0, o0 = _opt(**kw)
    m1, o1 = _opt(**kw, cw_lowp_gemms="sketch_batched")
    _steps(o0, m0, 0, 9)
    _steps(o1, m1, 0, 9)
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.isfinite(a).all() and ((a - b).norm() / b.norm()).item() < 2e-2
    with pytest.raises(ValueError, match="alternatives"):
        _opt(cw_lowp_gemms="sketch_fp16c,sketch_batched")


def test_fused_sketch_option_matches_default():
    """cw_lowp_gemms 'sketch_fused' (CPU: the reference arithmetic): parameters through refreshes equal the default
    sketch's to fp32 rounding."""
    kw = dict(cw_fold_apply=True, lowrank_refresh_every=3, lowrank_state="fp32")
    m0, o0 = _opt(**kw)
    m1, o1 = _opt(**kw, cw_lowp_gemms="sketch_fused")
    _steps(o0, m0, 0, 9)
    _steps(o1, m1, 0, 9)
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert ((a - b).norm() / b.norm()).item() < 1e-4
