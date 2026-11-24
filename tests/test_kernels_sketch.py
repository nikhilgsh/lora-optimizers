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


# ── cw_step_fuse "sketch_g" / "sketch_wide" ─────────────────────────────────────────────────────────────────────

def test_sketch_ref_gs_is_scaled_gradient():
    """sketch_update_ref(g, gs) is the update of the gradient gs * g (the scale enters twice)."""
    K, U, G, gs, dws, Ny0 = _case()
    s = torch.tensor(0.37)
    a, b = Ny0.clone(), Ny0.clone()
    sketch_update_ref(a, gs[0], dws[0], K, U, G, 0.9, gs=s)
    sketch_update_ref(b, gs[0] * s, dws[0], K, U, G, 0.9)
    assert torch.equal(a, b)


@pytest.mark.skipif(not (torch.cuda.is_available() and triton_dot_ok()), reason="needs a GPU whose tl.dot compiles")
@pytest.mark.parametrize("transposed", [False, True])
def test_gpu_gs_and_wide_match_reference(transposed):
    """GPU: the gs-scaled update and the wide projection equal the fp32 reference to TF32 rounding, for a contiguous
    g and for side B's transposed view of a (n, d, r) buffer; wide changes only the summation order."""
    from lora_playground.kernels.sketch import wide_ok
    gen = torch.Generator(device="cuda").manual_seed(0)
    n, r, d, k, ell = 3, 128, 1000, 128, 192
    assert wide_ok(r, k, ell)
    g = torch.randn(n, d, r, device="cuda", generator=gen).transpose(-2, -1) if transposed else \
        torch.randn(n, r, d, device="cuda", generator=gen)
    dw = torch.rand(n, d, device="cuda", generator=gen) + 0.5
    U = torch.randn(n, d, k, device="cuda", generator=gen) / d ** 0.5
    G = torch.randn(n, d, ell - k, device="cuda", generator=gen) / d ** 0.5
    Ny0 = torch.randn(n, d, ell, device="cuda", generator=gen)
    s = torch.tensor(0.37, device="cuda")
    ref = Ny0.clone()
    tf = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    sketch_update_ref(ref, g, dw, None, U, G, 0.9, gs=s)
    torch.backends.cuda.matmul.allow_tf32 = tf
    inc = ref - 0.9 * Ny0
    for gs_, wide in ((s, False), (s, True), (None, True)):
        a = Ny0.clone()
        sketch_update(a, g if gs_ is not None else g * s, dw, None, U, G, 0.9, gs=gs_, wide=wide)
        assert ((a - ref).norm() / inc.norm()).item() < 2e-3, (gs_ is not None, wide)
    a = Ny0.clone()                                             # sq: the column sums of squares of g as passed
    _, sq = sketch_update(a, g, dw, None, U, G, 0.9, gs=s, wide=True, sq=True)
    assert ((a - ref).norm() / inc.norm()).item() < 2e-3
    torch.testing.assert_close(sq, (g * g).sum(-2), rtol=1e-5, atol=0)


@pytest.mark.parametrize("fuse", ["sketch_g,sketch_wide", "sketch_g,sketch_wide,sketch_sq"])
@pytest.mark.parametrize("compiled", [False, True])
def test_sketch_g_wide_option_matches_sketch_fused(compiled, fuse):
    """cw_step_fuse 'sketch_g,sketch_wide[,sketch_sq]' on the stacked state with a clip coefficient != 1 (CPU: the
    reference arithmetic, where s g is formed the same way): parameters and Ny through refreshes equal plain
    sketch_fused's (bitwise eager without sketch_sq, whose Q / P sums are s² sum g² instead of sum (s g)²; fp32
    rounding otherwise)."""
    kw = dict(cw_fold_apply=True, lowrank_refresh_every=3, lowrank_state="fp32", cw_stacked_state=True,
              cw_lowp_gemms="sketch_fused")

    def run(fuse):
        m, o = _opt(**kw, cw_step_fuse=fuse)
        if compiled:
            torch._dynamo.reset()
            o.enable_step_compile(mode="default", fullgraph=True, static_step=True)
        o.grad_scale_buf.fill_(0.37)
        gen = torch.Generator().manual_seed(3)
        for t in range(7):
            o.zero_grad(set_to_none=True)
            for p in m.parameters():
                p.grad.add_(torch.randn(p.shape, generator=gen))      # in place: the grads are the buffer views
            o.step()
        return m, o
    m0, o0 = run("")
    m1, o1 = run(fuse)
    assert o1._fuse_parts == set(fuse.split(","))
    bitwise = not compiled and "sketch_sq" not in fuse
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.isfinite(a).all()
        if bitwise:
            assert torch.equal(a, b)
        else:
            assert ((a - b).norm() / b.norm()).item() < 1e-5
    for i in o0.pair_state:
        for k in ("Q", "P"):
            torch.testing.assert_close(o1.pair_state[i][k], o0.pair_state[i][k], rtol=1e-5, atol=0)
    for s0, s1 in zip(o0._lr_store.values(), o1._lr_store.values()):
        assert s0["Ny"].abs().max() > 0
        if bitwise:
            assert torch.equal(s0["Ny"], s1["Ny"])


def test_sketch_g_refused_off_config():
    with pytest.raises(ValueError, match="sketch_fused"):
        _opt(cw_fold_apply=True, cw_stacked_state=True, cw_step_fuse="sketch_g")
    with pytest.raises(ValueError, match="cw_stacked_state"):
        _opt(cw_fold_apply=True, cw_lowp_gemms="sketch_fused", cw_step_fuse="sketch_g")
    with pytest.raises(ValueError, match="sketch_wide"):
        _opt(cw_fold_apply=True, cw_lowp_gemms="sketch_fused", cw_step_fuse="sketch_sq")
