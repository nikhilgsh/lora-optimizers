"""cw_fold_apply, cw_mfro_gram_resync and cw_lowp_gemms="mfro_fp16" (LowRankCurvatureWhitenLoRA, CPU).

Checked:
  * msign_gram_shared with an output operand Y = Z T equals msign(Z) T (fp32 and fp16), and without Y is unchanged;
  * merged_fro_step(state=...): given the exact Grams it is bitwise the stateless rule, and it advances the state to
    the post-step factors' Grams; fp16 Grams move only s;
  * cw_fold_apply: 7 steps (with refreshes) match the unfolded step to fp32 rounding, for compact and fp32 state,
    the eigh and ns refresh cores and d-side power 1/2; with apply_fp16 it stays close; it is refused off its
    supported configuration;
  * cw_mfro_gram_resync: matches the stateless rule to fp32 rounding, and a checkpoint resumed with both new flags
    continues bitwise.
"""
import pytest
import torch
from torch import nn

from lora_playground.optim import (LowRankCurvatureWhitenLoRA as LR, build_optimizer, merged_fro_step,
                                   msign_gram_shared)
from tests.test_lowrank_floor_prequential import PROD, Tiny


def _opt(seed=0, **kw):
    torch.manual_seed(seed)
    m = Tiny(24)
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    kw.setdefault("lowrank_state", "compact")
    kw.setdefault("lowrank_refresh_every", 3)
    kw.setdefault("polar_method", "polar_express")      # production msign (the fold needs Gram-form PolarExpress)
    kw.setdefault("ns_steps", 8)
    return m, LR(m, lr=1e-2, **PROD, lowrank_rank=3, lowrank_oversample=2, **kw)


def _run(kw, steps=7):
    m, o = _opt(**kw)
    for t in range(steps):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        o.step()
    return m, o


def _rel(a, b):
    return ((a - b).norm() / b.norm()).item()


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_msign_shared_output_operand(precision):
    """One routine for DiMuon and the recipe: the Y output operand returns msign(Z) T for Y = Z T, and the call
    without it is unchanged (A orientation r x d and B orientation d x r)."""
    g = torch.Generator().manual_seed(0)
    for shape in ((5, 4, 30), (5, 30, 4)):
        z = torch.randn(*shape, generator=g)
        T = torch.randn(30, 30, generator=g) / 30 ** 0.5
        y = z @ T if shape[-1] == 30 else T @ z
        ref = msign_gram_shared((z,), 8, precision)[0]
        out = msign_gram_shared((z,), 8, precision, Ys=(y,))[0]
        want = ref @ T if shape[-1] == 30 else T @ ref
        tol = 2e-3 if precision == "fp16" else 1e-4      # fp16: the restarted iterate vs Q_total rounded to fp16
        torch.testing.assert_close(out, want, rtol=tol, atol=tol)


def _AB(n=3, r=4, din=20, dout=16):
    g = torch.Generator().manual_seed(1)
    return (torch.randn(n, r, din, generator=g), torch.randn(n, dout, r, generator=g),
            torch.randn(n, r, din, generator=g), torch.randn(n, dout, r, generator=g))


def test_merged_fro_state_bitwise_and_advances():
    A, B, WA, WB = _AB()
    dA0, dB0, s0, h0 = merged_fro_step(A, B, WA, WB, 0.1, 2.0, 1.5)
    st = {"BtB": B.transpose(-2, -1) @ B, "AAt": A @ A.transpose(-2, -1)}
    dA1, dB1, s1, h1 = merged_fro_step(A, B, WA, WB, 0.1, 2.0, 1.5, state=st)
    assert torch.equal(dA0, dA1) and torch.equal(dB0, dB1) and torch.equal(s0, s1) and torch.equal(h0, h1)
    A2, B2 = A + dA1, B + dB1
    torch.testing.assert_close(st["BtB"], B2.transpose(-2, -1) @ B2, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(st["AAt"], A2 @ A2.transpose(-2, -1), rtol=1e-5, atol=1e-4)


def test_merged_fro_fp16_grams_move_only_s():
    A, B, WA, WB = _AB()
    dA0, _, s0, _ = merged_fro_step(A, B, WA, WB, 0.1, 2.0, 1.5)
    dA2, _, s2, _ = merged_fro_step(A, B, WA, WB, 0.1, 2.0, 1.5, gram_dtype=torch.float16)
    ratio = s2 / s0
    torch.testing.assert_close(dA2, dA0 * ratio.view(-1, 1, 1), rtol=1e-6, atol=0)
    assert ((ratio - 1).abs() < 2e-3).all(), ratio


@pytest.mark.parametrize("kw", [{}, {"lowrank_state": "fp32"}, {"lowrank_dside_power": 0.5},
                                {"lowrank_refresh_core": "ns", "lowrank_refresh_basis": "cholqr"}])
def test_fold_matches_unfolded(kw):
    m0, o0 = _run(kw)
    m1, o1 = _run({**kw, "cw_fold_apply": True})
    assert o1._fold_on and all("UtU" in s for s in o1._lr_store.values())
    assert any(int(s["nref"].max()) > 0 for s in o1._lr_store.values())     # refreshes happened
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert _rel(a, b) < 1e-4, _rel(a, b)


def test_fold_refuses_lowp_apply():
    with pytest.raises(ValueError, match="apply"):
        _opt(cw_fold_apply=True, cw_lowp_gemms="apply_fp16")


def test_fold_gram_is_psd_under_tf32_like_rounding():
    """The fold's Gram is z zᵀ (one matrix with itself): PSD to accumulation rounding even when its operands carry
    TF32-sized (2^-11 relative) rounding. A Gram y aᵀ of two different rounded matrices is not, and its negative
    eigenvalues blew PolarExpress up in the compiled step."""
    torch.manual_seed(0)
    d, r, k = 512, 16, 8
    U = torch.linalg.qr(torch.randn(d, k, dtype=torch.float64))[0]
    K = torch.logspace(-8, 0, k, dtype=torch.float64)                  # an ill-conditioned refresh
    a = torch.randn(r, d, dtype=torch.float64) * 1e-3
    def tf32(x):
        return x * (1 + (torch.rand_like(x) - 0.5) * 2 ** -10)
    Rinvh = torch.eye(d, dtype=torch.float64) + U @ torch.diag(K.rsqrt() - 1) @ U.T
    z = tf32(a @ Rinvh)
    y = tf32(z @ Rinvh)
    ev_zz = torch.linalg.eigvalsh(z @ z.T)
    ev_ya = torch.linalg.eigvalsh(0.5 * (y @ a.T + a @ y.T))
    assert ev_zz.min() > -1e-12 * ev_zz.max()
    assert ev_ya.min() < -1e-6 * ev_ya.max()          # the failure mode the z zᵀ Gram removes


def test_fold_refused_off_config():
    with pytest.raises(ValueError, match="msign_precision"):
        _opt(cw_fold_apply=True, msign_precision="bf16")


def test_fold_fp16_msign_close_to_unfolded_fp16():
    """fold + fp16 r x r iterations vs the unfolded step's fp16 msign (msign_gram_shared): same operand precision
    in the iterations, so close; both near the fp32 step."""
    m0, _ = _run({"msign_precision": "fp16"})
    m1, _ = _run({"msign_precision": "fp16", "cw_fold_apply": True})
    m2, _ = _run({})
    for a, b, c in zip(m1.parameters(), m0.parameters(), m2.parameters()):
        assert _rel(a, b) < 5e-3 and _rel(a, c) < 5e-3, (_rel(a, b), _rel(a, c))


@pytest.mark.parametrize("parts", ["", "mfro_fp16"])
def test_mfro_state_matches_stateless(parts):
    m0, _ = _run({"cw_lowp_gemms": parts})
    m1, o1 = _run({"cw_lowp_gemms": parts, "cw_mfro_gram_resync": 4})
    assert o1._mfro_grams
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert _rel(a, b) < (1e-5 if not parts else 3e-3), _rel(a, b)


def test_mfro_fp16_close_to_fp32():
    m0, _ = _run({})
    m1, _ = _run({"cw_lowp_gemms": "mfro_fp16"})
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert _rel(a, b) < 3e-3


def test_new_flags_reach_class_and_resume_bitwise(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper, _step_once, _ToyModel

    def make(model):
        return build_optimizer(model, optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", cw_merged_fro=True, lowrank_rank=2,
                               lowrank_oversample=1, lowrank_refresh_every=4, lowrank_state="compact",
                               polar_method="polar_express", muon_ns_steps=8, cw_fold_apply=True, cw_mfro_gram_resync=3, cw_lowp_gemms="mfro_fp16")

    def init(model):
        for p in model.parameters():
            nn.init.normal_(p, std=0.3)
        return model
    x, y = torch.randn(2, 8), torch.randn(2, 8)
    torch.manual_seed(0)
    src_model = _PeftLikeWrapper(init(_ToyModel()))
    src = make(src_model.inner)
    assert src._fold_on and src.cw_mfro_gram_resync == 3 and src._lowp_parts == {"mfro_fp16"}
    for _ in range(6):
        _step_once(src_model.inner, src, x, y)
    ckpt = ckpt_dir_for_step(tmp_path / "fm", step=6)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=6,
                    total_tokens=1, resume_segment=0, cfg_snapshot={"command": "test"})
    torch.manual_seed(99)
    dst_model = _PeftLikeWrapper(init(_ToyModel()))
    dst = make(dst_model.inner)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    _equal_state(src, dst)
    # resume re-forms the running Grams exactly from the loaded factors; the source keeps its running copy, so
    # compare the source after the same re-form
    src._mfro_grams.clear()
    for _ in range(6):
        _step_once(src_model.inner, src, x, y)
        _step_once(dst_model.inner, dst, x, y)
    for (k, a), (_, b) in zip(src_model.inner.named_parameters(), dst_model.inner.named_parameters()):
        assert torch.equal(a, b), k


@pytest.mark.parametrize("kw", [{"cw_fold_apply": True}, {"cw_fold_apply": True, "cw_mfro_gram_resync": 3}])
def test_new_flags_compile_fullgraph(kw):
    """A graph break (dynamo cannot trace __dict__.setdefault) ran the whole compiled step eagerly: 27.9 -> 38.4 ms
    per B1 step on Blackwell. fullgraph=True turns any break into an error."""
    m, o = _opt(**kw)
    o.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    for t in range(4):
        g = torch.Generator().manual_seed(t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        o.step()
    assert all(torch.isfinite(p).all() for p in m.parameters())


# ── cw_stacked_state ────────────────────────────────────────────────────────────────────────────────────────

def _run_backward(kw, steps=6, accum=1):
    """Real autograd (not assigned grads): a linear readout through both LoRA pairs, zero_grad(set_to_none=True)
    as the trainer calls it, `accum` microbatches per step."""
    m, o = _opt(**kw)
    g = torch.Generator().manual_seed(5)
    for t in range(steps):
        o.zero_grad(set_to_none=True)
        for _ in range(accum):
            x = torch.randn(3, 24, generator=g)
            h = x @ m.l1.lora_A["default"].weight.T @ m.l1.lora_B["default"].weight.T
            y = h @ m.l2.lora_A["default"].weight.T @ m.l2.lora_B["default"].weight.T
            (y.square().mean() / accum).backward()
        o.step()
    return m, o


@pytest.mark.parametrize("accum", [1, 2])
def test_stacked_state_bitwise_and_views(accum):
    m0, _ = _run_backward({"cw_fold_apply": True}, accum=accum)
    m1, o1 = _run_backward({"cw_fold_apply": True, "cw_stacked_state": True}, accum=accum)
    o1._stk_check()                                  # still views after zero_grad(set_to_none=True) + backward
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.equal(a, b)


def test_stacked_state_resume_bitwise(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper, _step_once, _ToyModel

    def make(model):
        return build_optimizer(model, optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", cw_merged_fro=True, lowrank_rank=2,
                               lowrank_oversample=1, lowrank_refresh_every=4, lowrank_state="compact",
                               polar_method="polar_express", muon_ns_steps=8, cw_fold_apply=True,
                               cw_stacked_state=True)

    def init(model):
        for p in model.parameters():
            nn.init.normal_(p, std=0.3)
        return model
    x, y = torch.randn(2, 8), torch.randn(2, 8)
    torch.manual_seed(0)
    src_model = _PeftLikeWrapper(init(_ToyModel()))
    src = make(src_model.inner)
    for _ in range(5):
        _step_once(src_model.inner, src, x, y)
    ckpt = ckpt_dir_for_step(tmp_path / "st", step=5)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=5,
                    total_tokens=1, resume_segment=0, cfg_snapshot={"command": "test"})
    torch.manual_seed(99)
    dst_model = _PeftLikeWrapper(init(_ToyModel()))
    dst = make(dst_model.inner)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    dst._stk_check()
    _equal_state(src, dst)
    for _ in range(5):
        _step_once(src_model.inner, src, x, y)
        _step_once(dst_model.inner, dst, x, y)
    for (k, a), (_, b) in zip(src_model.inner.named_parameters(), dst_model.inner.named_parameters()):
        assert torch.equal(a, b), k


def test_stacked_state_compile_fullgraph():
    m, o = _opt(cw_fold_apply=True, cw_stacked_state=True, cw_mfro_gram_resync=3)
    o.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    gen = torch.Generator().manual_seed(3)
    for t in range(4):
        o.zero_grad(set_to_none=True)
        for p in m.parameters():
            p.grad.add_(torch.randn(p.shape, generator=gen))      # in place: the grads are the buffer views
        o.step()
    o._stk_check()
    assert all(torch.isfinite(p).all() for p in m.parameters())


def test_trainer_norms_and_clip_on_stacked_buffers():
    """training_kernel: with stacked buffers the global norms are one pass per buffer (within 2 ulp of the per-tensor
    path) and the clip matches torch.nn.utils.clip_grad_norm_ (recipe --cw_stacked_state and DiMuon
    --dimuon_stacked_state)."""
    from lora_playground.step_compile import enable_step_compile
    from lora_playground.third_party.dimuon import Dimuon
    from lora_playground.training_kernel import _clip_grad_norm_buffers, _compute_global_norms, _stacked_buffers
    m, o = _opt(cw_fold_apply=True, cw_stacked_state=True)
    torch.manual_seed(4)
    ps = [nn.Parameter(torch.randn(4, 16) * 0.1), nn.Parameter(torch.randn(16, 4) * 0.1),
          nn.Parameter(torch.randn(4, 16) * 0.1), nn.Parameter(torch.randn(16, 4) * 0.1)]
    dm = Dimuon(ps, lr=1e-3)
    enable_step_compile(dm, backend="aot_eager", whole_step=True, stacked=True)
    holder = nn.Module()
    holder.ps = nn.ParameterList(ps)
    for model, opt in ((m, o), (holder, dm)):
        opt.zero_grad(set_to_none=True)
        g = torch.Generator().manual_seed(9)
        for p in model.parameters():
            p.grad.add_(torch.randn(p.shape, generator=g))
        st = _stacked_buffers(model, opt)
        assert st is not None
        a, b = _compute_global_norms(model), _compute_global_norms(model, st)
        assert a["n_params_with_grad"] == b["n_params_with_grad"] and a["n_non_finite_grads"] == b["n_non_finite_grads"]
        for k in ("param_l2", "grad_l2"):
            assert abs(a[k] - b[k]) <= 2 * torch.finfo(torch.float32).eps * abs(a[k]), (k, a[k], b[k])
        ref = [p.grad.clone() for p in model.parameters()]
        refp = [nn.Parameter(p.detach().clone()) for p in model.parameters()]
        for rp, r in zip(refp, ref):
            rp.grad = r
        torch.nn.utils.clip_grad_norm_(refp, 0.5)
        _clip_grad_norm_buffers(st[1], 0.5)
        for p, rp in zip(model.parameters(), refp):
            torch.testing.assert_close(p.grad, rp.grad, rtol=1e-6, atol=0)


def test_sketch_fp16c_close_to_fp32():
    # The parameters, not Ny: a refresh re-seeds Ny from the new U, whose column signs are arbitrary, so raw Ny is
    # not comparable across runs once a refresh has happened (refresh every 3 steps here).
    m0, o0 = _run({"cw_fold_apply": True})
    m1, o1 = _run({"cw_fold_apply": True, "cw_lowp_gemms": "sketch_fp16c"})
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.isfinite(a).all() and _rel(a, b) < 1e-2
    with pytest.raises(ValueError, match="alternatives"):
        _opt(cw_lowp_gemms="sketch_fp16,sketch_fp16c")


def test_clip_reuses_total_norm():
    from lora_playground.training_kernel import _clip_grad_norm_buffers
    torch.manual_seed(0)
    gb = [torch.randn(3, 8, 16), torch.randn(3, 16, 8)]
    a = [g.clone() for g in gb]
    total = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gb])).item()
    _clip_grad_norm_buffers(a, 0.5)
    _clip_grad_norm_buffers(gb, 0.5, total=total)
    for x, y in zip(a, gb):
        torch.testing.assert_close(x, y, rtol=1e-6, atol=0)


@pytest.mark.parametrize("which", ["recipe", "dimuon"])
def test_fused_grad_scale_equals_scaled_grads(which):
    """grad_scale_buf = c (the trainer's fused clip) gives the same trajectory as grads multiplied by c in place."""
    from lora_playground.step_compile import enable_step_compile
    from lora_playground.third_party.dimuon import Dimuon

    def build():
        if which == "recipe":
            m, o = _opt(cw_fold_apply=True, cw_stacked_state=True)
            return list(m.parameters()), o
        torch.manual_seed(4)
        ps = [nn.Parameter(torch.randn(4, 16) * 0.1), nn.Parameter(torch.randn(16, 4) * 0.1)]
        o = Dimuon(ps, lr=1e-3)
        enable_step_compile(o, backend="aot_eager", whole_step=True, stacked=True)
        return ps, o
    (pa, oa), (pb, ob) = build(), build()
    for t in range(5):
        c = 0.3 + 0.1 * t
        g = torch.Generator().manual_seed(50 + t)
        grads = [torch.randn(p.shape, generator=g) for p in pa]
        for o in (oa, ob):
            o.zero_grad(set_to_none=True)
        for p, q, gr in zip(pa, pb, grads):
            p.grad.add_(gr * c)
            q.grad.add_(gr)
        ob.grad_scale_buf.fill_(c)
        oa.step(); ob.step()
        ob.grad_scale_buf.fill_(1.0)
    for a, b in zip(pa, pb):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)


# ── msign: norm from the Gram trace (no d-sized scaled copy) and fold_fp16 ──────────────────────────────────

@pytest.mark.parametrize("restart_at,with_y", [(2, False), (2, True), (None, False), (None, True)])
def test_gram_norm_from_trace_matches_explicit(restart_at, with_y):
    """gram_norm_eps: the scale c = 1/((‖X‖_F + eps) safety) on r x r factors equals normalizing X (and Y) first."""
    import lora_playground.optim as O
    g = torch.Generator().manual_seed(3)
    Xs = [torch.randn(3, 6, 40, generator=g) * 7.0, torch.randn(2, 30, 6, generator=g) * 0.01]
    Ys = [x @ torch.randn(x.shape[-1], x.shape[-1], generator=g) if x.shape[-2] < x.shape[-1]
          else torch.randn(x.shape[-2], x.shape[-2], generator=g) @ x for x in Xs] if with_y else None
    nrm = [x.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-8 for x in Xs]
    ref = O._polar_express_gram_multi([x / n for x, n in zip(Xs, nrm)], nsteps=8, restart_at=restart_at,
                                      Ys=None if Ys is None else [y / n for y, n in zip(Ys, nrm)])
    out = O._polar_express_gram_multi(Xs, nsteps=8, restart_at=restart_at, Ys=Ys, gram_norm_eps=1e-8)
    for o, r in zip(out, ref):
        assert o.shape == r.shape and _rel(o, r) < 1e-5, _rel(o, r)


def test_fold_fp16_close_and_scale_buffer():
    m0, o0 = _run({"cw_fold_apply": True})
    m1, o1 = _run({"cw_fold_apply": True, "cw_lowp_gemms": "fold_fp16"})
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.isfinite(a).all() and _rel(a, b) < 1e-2, _rel(a, b)
    assert o1._fold_amax and all(torch.isfinite(v).all() and (v > 0).all() for v in o1._fold_amax.values())
    with pytest.raises(ValueError, match="requires cw_fold_apply"):
        _opt(cw_lowp_gemms="fold_fp16")


def test_fold_fp16_scale_is_exact_power_of_two():
    """Eager: the scale is 2^-ceil(log2 max|a|) of the CURRENT a (a power of two, so removing it is exact), and
    max|a| is stored for the traced step."""
    m, o = _opt(cw_fold_apply=True, cw_lowp_gemms="fold_fp16")
    a = torch.randn(1, 4, 24)
    s1 = o._fold_ascale([0], "A", a)
    s2 = o._fold_ascale([0], "A", a * 2.0 ** 20)
    assert (s1 / s2).item() == 2.0 ** 20
    assert torch.equal(torch.log2(s1), torch.round(torch.log2(s1)))
    assert (a * s1).abs().max() <= 1.0 < 2 * (a * s1).abs().max()
    assert o._fold_amax[((0,), "A")].item() == (a * 2.0 ** 20).abs().max().item()


def test_fold_fp16_compile_fullgraph():
    m, o = _opt(cw_fold_apply=True, cw_mfro_gram_resync=3,
                cw_lowp_gemms="fold_fp16,sketch_fp16c,mfro_fp16c")
    o.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    for t in range(4):
        g = torch.Generator().manual_seed(t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        o.step()
    assert all(torch.isfinite(p).all() for p in m.parameters())


@pytest.mark.parametrize("lora_plus", [1.0, 16.0])
def test_merged_fro_fp16c_moves_only_s(lora_plus):
    """gram_dtype="fp16c": the directions are the fp32 rule's; only s moves (fp16 dA dAᵀ, dBᵀ dB), with and without
    the running-Gram state, and the LoRA+ multiplier does not push the fp16 product past its range."""
    A, B, WA, WB = _AB(din=300, dout=200)
    for st in (None, "state"):
        mk = lambda: (None if st is None else {"BtB": B.transpose(-2, -1) @ B, "AAt": A @ A.transpose(-2, -1)})
        dA0, dB0, s0, _ = merged_fro_step(A, B, WA, WB, 0.1, 2.0, lora_plus, state=mk())
        dA2, dB2, s2, _ = merged_fro_step(A, B, WA, WB, 0.1, 2.0, lora_plus, gram_dtype="fp16c", state=mk())
        ratio = s2 / s0
        assert torch.isfinite(s2).all() and ((ratio - 1).abs() < 2e-3).all(), ratio
        torch.testing.assert_close(dB2, dB0 * ratio.view(-1, 1, 1), rtol=1e-5, atol=0)
    with pytest.raises(ValueError, match="fp16c"):
        merged_fro_step(A, B, WA, WB, 0.1, 2.0, 1.0, factor_norm="keep", gram_dtype="fp16c")


def test_mfro_fp16c_close_to_fp32():
    m0, _ = _run({"cw_mfro_gram_resync": 3})
    m1, _ = _run({"cw_mfro_gram_resync": 3, "cw_lowp_gemms": "mfro_fp16c"})
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.isfinite(a).all() and _rel(a, b) < 3e-3, _rel(a, b)
    with pytest.raises(ValueError, match="alternatives"):
        _opt(cw_lowp_gemms="mfro_fp16,mfro_fp16c")


def test_fold_fp16_from_lora_init_zero_B():
    """LoRA starts at B = 0: every A gradient, so every A-side fold input, is zero at step 1. A stale scale seeded
    from that (the floor) overflowed step 2's fp16 cast (NaN on the real model). The step stays eager until every
    stored max|a| clears the floor, then compiles; parameters stay finite and close to the fp32 fold."""
    def run(parts):
        m, o = _opt(cw_fold_apply=True, cw_lowp_gemms=parts)
        for mod in (m.l1, m.l2):
            nn.init.zeros_(mod.lora_B["default"].weight)
        if parts:
            o.enable_step_compile(mode="default", fullgraph=True, static_step=True)
        for t in range(5):
            g = torch.Generator().manual_seed(t)
            for name, p in m.named_parameters():
                p.grad = torch.randn(p.shape, generator=g)
            for mod in (m.l1, m.l2):                        # B = 0 at step 1  =>  dL/dA = 0 at step 1
                if t == 0:
                    mod.lora_A["default"].weight.grad.zero_()
            o.step()
        return m, o
    m0, _ = run("")
    m1, o1 = run("fold_fp16")
    assert o1._fold_amax_ok
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.isfinite(a).all() and _rel(a, b) < 1e-2, _rel(a, b)


@pytest.mark.parametrize("gscale", [1.0, 1e-4])
def test_sketch_fp16c_scale_free(gscale):
    """sketch_fp16c's per-pair scale: Ny before the first refresh matches the fp32 sketch at any gradient scale (a
    constant prescale lost the increment to fp16 subnormals at small scale: max|Zw| ~1e-3 early in B1 training)."""
    def ny(parts):
        m, o = _opt(cw_fold_apply=True, cw_lowp_gemms=parts, lowrank_refresh_every=50, lowrank_state="fp32")
        for t in range(3):
            g = torch.Generator().manual_seed(t)
            for p in m.parameters():
                p.grad = torch.randn(p.shape, generator=g) * gscale
            o.step()
        return [s["Ny"].clone() for s in o._lr_store.values()]
    for a, b in zip(ny("sketch_fp16c"), ny("")):
        assert b.abs().max() > 0 and _rel(a, b) < 2e-3, _rel(a, b)


@pytest.mark.parametrize("stacked", [False, True])
def test_bf16_momentum_close_and_stored_bf16(stacked):
    """cw_momentum_dtype='bf16': momentum stored bf16 (formed in fp32, used unrounded), parameters close to the fp32
    momentum run; refused values."""
    kw = dict(cw_fold_apply=True, cw_stacked_state=stacked)
    if stacked:
        m0, o0 = _run_backward(kw)
        m1, o1 = _run_backward({**kw, "cw_momentum_dtype": "bf16"})
    else:
        m0, o0 = _run(kw)
        m1, o1 = _run({**kw, "cw_momentum_dtype": "bf16"})
    assert all(st["m_A"].dtype == torch.bfloat16 for st in o1.pair_state.values())
    assert all(st["m_A"].dtype == torch.float32 for st in o0.pair_state.values())
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.isfinite(a).all() and _rel(a, b) < 2e-2, _rel(a, b)
    with pytest.raises(ValueError, match="cw_momentum_dtype"):
        _opt(cw_momentum_dtype="fp16")
# ── cw_step_fuse "u16": persistent fp16 U ─────────────────────────────────────────────────────────────────────

_U16_BASE = {"cw_fold_apply": True, "cw_lowp_gemms": "fold_fp16,sketch_fp16c"}


def _u16_matches_int8(o):
    for s in o._lr_store.values():
        assert torch.equal(s["Uh"], LR._dq8(s["Uq"], s["Us"], s["Ny"].shape[1]).half())


@pytest.mark.parametrize("compiled", [False, True])
def test_u16_bitwise_and_follows_refresh(compiled):
    """The persistent fp16 U is the per-step dequantization's value, so the trajectory is bitwise unchanged
    (eager and compiled), and it follows U through refreshes (refresh every 3 steps, 7 steps)."""
    def run(fuse):
        m, o = _opt(**_U16_BASE, cw_step_fuse=fuse)
        if compiled:
            torch._dynamo.reset()        # each arm compiles fresh (the recompile limit is per code object)
            o.enable_step_compile(mode="default", fullgraph=True, static_step=True)
        for t in range(7):
            g = torch.Generator().manual_seed(1000 + t)
            for p in m.parameters():
                p.grad = torch.randn(p.shape, generator=g)
            o.step()
        return m, o
    m0, _ = run("")
    m1, o1 = run("u16")
    assert any(int(s["nref"].max()) > 0 for s in o1._lr_store.values())     # refreshes happened
    _u16_matches_int8(o1)
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.equal(a, b)


def test_u16_refused_off_config():
    with pytest.raises(ValueError, match="u16"):
        _opt(cw_fold_apply=True, cw_step_fuse="u16")                         # no fp16 reader
    with pytest.raises(ValueError, match="unknown"):
        _opt(**_U16_BASE, cw_step_fuse="nope")


def test_u16_checkpoint_round_trip(tmp_path):
    """The fp16 U is not checkpointed: a resume rebuilds it from the loaded int8 U and continues bitwise."""
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper, _step_once, _ToyModel

    def make(model):
        return build_optimizer(model, optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", cw_merged_fro=True, lowrank_rank=2,
                               lowrank_oversample=1, lowrank_refresh_every=4, lowrank_state="compact",
                               polar_method="polar_express", muon_ns_steps=8, cw_fold_apply=True,
                               cw_lowp_gemms="fold_fp16,sketch_fp16c", cw_step_fuse="u16")

    def init(model):
        for p in model.parameters():
            nn.init.normal_(p, std=0.3)
        return model
    x, y = torch.randn(2, 8), torch.randn(2, 8)
    torch.manual_seed(0)
    src_model = _PeftLikeWrapper(init(_ToyModel()))
    src = make(src_model.inner)
    assert src._fuse_parts == {"u16"} and src.cw_step_fuse == "u16"
    for _ in range(6):
        _step_once(src_model.inner, src, x, y)
    assert any(int(s["nref"].max()) > 0 for s in src._lr_store.values())
    ckpt = ckpt_dir_for_step(tmp_path / "u16", step=6)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=6,
                    total_tokens=1, resume_segment=0, cfg_snapshot={"command": "test"})
    keys = {k for st in src.state_dict()["state"].values() for k in st}
    assert not any("Uh" in k for k in keys), keys                 # the fp16 copy is not serialized
    torch.manual_seed(99)
    dst_model = _PeftLikeWrapper(init(_ToyModel()))
    dst = make(dst_model.inner)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    _equal_state(src, dst)
    _u16_matches_int8(dst)
    for a, b in zip(src._lr_store.values(), dst._lr_store.values()):
        assert torch.equal(a["Uh"], b["Uh"])
    for _ in range(6):
        _step_once(src_model.inner, src, x, y)
        _step_once(dst_model.inner, dst, x, y)
    for (k, a), (_, b) in zip(src_model.inner.named_parameters(), dst_model.inner.named_parameters()):
        assert torch.equal(a, b), k


# ── cw_step_fuse "mfro": W from msign's output product, merged-rule Grams from W ──────────────────────────────

@pytest.mark.parametrize("lora_plus", [1.0, 16.0])
@pytest.mark.parametrize("with_state", [False, True])
def test_merged_fro_wgram_matches_rule(lora_plus, with_state):
    """Same algebra as merged_fro_step(factor_norm="fro", fp32 Grams): updates, s, floor flags and the advanced
    running Grams agree to fp32 rounding; an all-zero W takes no step on that factor, like W / max(||W||, tiny)."""
    from lora_playground.optim import merged_fro_step_wgram
    A, B, WA, WB = _AB(din=300, dout=200)
    WA[1].zero_()
    mk = lambda: (None if not with_state else {"BtB": B.transpose(-2, -1) @ B, "AAt": A @ A.transpose(-2, -1)})
    s0, s1 = mk(), mk()
    dA0, dB0, sc0, h0 = merged_fro_step(A, B, WA, WB, 0.1, 2.0, lora_plus, state=s0)
    dA1, dB1, sc1, h1 = merged_fro_step_wgram(A, B, WA, WB, 0.1, 2.0, lora_plus, state=s1)
    assert torch.equal(h0, h1) and (dA1[1] == 0).all()
    torch.testing.assert_close(sc1, sc0, rtol=1e-5, atol=0)
    torch.testing.assert_close(dA1, dA0, rtol=1e-5, atol=1e-9)
    torch.testing.assert_close(dB1, dB0, rtol=1e-5, atol=1e-9)
    if with_state:
        for k in ("BtB", "AAt"):
            torch.testing.assert_close(s1[k], s0[k], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("compiled", [False, True])
def test_mfro_fuse_matches_unfused(compiled):
    """7 steps with refreshes, the production lowp parts and the running Grams: the fused unwhiten + merged rule
    tracks the unfused step to fp32 rounding (eager and compiled)."""
    base = {"cw_fold_apply": True, "cw_lowp_gemms": "fold_fp16,sketch_fp16c", "cw_mfro_gram_resync": 3}

    def run(fuse):
        m, o = _opt(**base, cw_step_fuse=fuse)
        if compiled:
            torch._dynamo.reset()        # each arm compiles fresh (the recompile limit is per code object)
            o.enable_step_compile(mode="default", fullgraph=True, static_step=True)
        for t in range(7):
            g = torch.Generator().manual_seed(1000 + t)
            for p in m.parameters():
                p.grad = torch.randn(p.shape, generator=g)
            o.step()
        return m, o
    m0, _ = run("")
    m1, o1 = run("mfro")
    assert o1._fuse_parts == {"mfro"}
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.isfinite(a).all() and _rel(a, b) < 1e-5, _rel(a, b)
    m2, _ = run("u16,mfro")
    for a, b in zip(m2.parameters(), m1.parameters()):
        assert torch.equal(a, b)                                            # u16 is bitwise on top of mfro


def test_mfro_fuse_refused_off_config():
    with pytest.raises(ValueError, match="mfro"):
        _opt(cw_step_fuse="mfro")                                           # no fold
    with pytest.raises(ValueError, match="mfro"):
        _opt(cw_fold_apply=True, cw_lowp_gemms="mfro_fp16c", cw_step_fuse="mfro")



def test_zy_h_yscale():
    """_lowrank_zy_h yscale: y comes back multiplied by it (the kernel that forms y applies mfro's D / s), z unchanged,
    both orientations."""
    g = torch.Generator().manual_seed(5)
    n, r, d, k = 3, 4, 40, 6
    U = torch.linalg.qr(torch.randn(n, d, k, generator=g))[0]
    lr = {}
    for side in ("A", "B"):
        C = torch.randn(n, k, generator=g) * 0.3
        lr[side] = (U, C, C)
        lr[side + "_sq"] = torch.diag_embed(2 * C) + C.unsqueeze(-1) * (U.mT @ U) * C.unsqueeze(-2)
        lr[side + "_h16"] = U.half()
    for side, shape, ys in (("A", (n, r, d), (n, 1, d)), ("B", (n, d, r), (n, d, 1))):
        a = torch.randn(*shape, generator=g) * 0.1
        c = torch.rand(*ys, generator=g) + 0.5
        z0, y0 = LR._lowrank_zy_h(lr, side, a)
        z1, y1 = LR._lowrank_zy_h(lr, side, a, yscale=c)
        assert torch.equal(z0, z1) and torch.equal(y0 * c, y1) and y1.shape == shape


def test_u16_fp32_state_bitwise():
    """u16 with fp32 state: the fp16 copy is U.half(), the cast the step would form; trajectory bitwise unchanged
    through refreshes, and the copy follows U."""
    kw = dict(_U16_BASE, lowrank_state="fp32")
    out = []
    for fuse in ("", "u16"):
        m, o = _opt(**kw, cw_step_fuse=fuse)
        for t in range(7):
            g = torch.Generator().manual_seed(1000 + t)
            for p in m.parameters():
                p.grad = torch.randn(p.shape, generator=g)
            o.step()
        out.append((m, o))
    (m0, _), (m1, o1) = out
    assert all(torch.equal(st["Uh"], st["U"].half()) for st in o1._lr_store.values())
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.equal(a, b)


def test_mfro_with_fp16k_matches_unfused_fp16k():
    """mfro with msign_precision fp16k (CPU: the kernel module's eager reference): the fused unwhiten + merged rule
    tracks the unfused fp16k step to fp32 rounding."""
    base = {"cw_fold_apply": True, "cw_lowp_gemms": "fold_fp16", "cw_mfro_gram_resync": 3, "msign_precision": "fp16k"}
    out = []
    for fuse in ("", "mfro"):
        m, o = _opt(**base, cw_step_fuse=fuse)
        for t in range(7):
            g = torch.Generator().manual_seed(1000 + t)
            for p in m.parameters():
                p.grad = torch.randn(p.shape, generator=g)
            o.step()
        out.append(m)
    for a, b in zip(out[1].parameters(), out[0].parameters()):
        assert torch.isfinite(a).all() and _rel(a, b) < 1e-4, _rel(a, b)
# ── cw_lowp_gemms fold_zfree: msign's Gram from a (a aᵀ + P C2 Pᵀ), z never formed ─────────────────────────────

def test_gram_corr_equals_z_form():
    """msign of the never-formed z with z zᵀ = a aᵀ + V Wᵀ equals msign of z itself, through the restart, A (r x d)
    and B (d x r) orientation: z = a X, y = a X², X = I + U C Uᵀ, V = P C2, W = P (P = a U, C2 = 2C + C UᵀU C)."""
    g = torch.Generator().manual_seed(5)
    d, k = 40, 6
    for shape in ((3, 5, d), (3, d, 5)):
        a = torch.randn(*shape, generator=g)
        U = torch.randn(3, d, k, generator=g) / d ** 0.5
        C = torch.randn(3, k, k, generator=g) * 0.3
        C = 0.5 * (C + C.transpose(-2, -1))
        C2 = 2 * C + C @ U.transpose(-2, -1) @ U @ C
        X = torch.eye(d) + U @ C @ U.transpose(-2, -1)
        left = shape[-1] != d
        z, y = (X @ a, X @ X @ a) if left else (a @ X, a @ X @ X)
        P = (U.transpose(-2, -1) @ a).transpose(-2, -1) if left else a @ U
        want = msign_gram_shared((z,), 8, Ys=(y,))[0]
        out = msign_gram_shared((a,), 8, Ys=(y,), gram_corr=((P @ C2, P),))[0]
        assert _rel(out, want) < 1e-4, _rel(out, want)


def test_fold_zfree_close_to_fold_fp16():
    m0, o0 = _run({"cw_fold_apply": True, "cw_lowp_gemms": "fold_fp16"})
    m1, o1 = _run({"cw_fold_apply": True, "cw_lowp_gemms": "fold_fp16,fold_zfree"})
    assert not o1._fold_zfree_kernel                        # CPU: torch products
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.isfinite(a).all() and _rel(a, b) < 1e-3, _rel(a, b)
    with pytest.raises(ValueError, match="fold_zfree"):
        _opt(cw_fold_apply=True, cw_lowp_gemms="fold_zfree")
    with pytest.raises(ValueError, match="fold_zfree"):
        _opt(cw_fold_apply=True, cw_lowp_gemms="fold_fp16,fold_zfree", msign_precision="fp16")


@pytest.mark.parametrize("mode", ["r", "none"])
def test_gram_corr_restart_modes_close_to_d_space(mode):
    """restart_mode 'r' (c² Q G Qᵀ) and 'none' agree with the d-space restart in fp32 on a benign input; both
    optimizer parts are refused without fold_zfree and together."""
    g = torch.Generator().manual_seed(6)
    a = torch.randn(3, 5, 40, generator=g)
    U = torch.randn(3, 40, 6, generator=g) / 40 ** 0.5
    C2 = -0.3 * torch.eye(6)
    P = a @ U
    y = a + (P @ C2) @ U.transpose(-2, -1)
    d = msign_gram_shared((a,), 8, Ys=(y,), gram_corr=((P @ C2, P),))[0]
    o = msign_gram_shared((a,), 8, Ys=(y,), gram_corr=((P @ C2, P),), restart_mode=mode)[0]
    assert _rel(o, d) < 1e-4, _rel(o, d)
    with pytest.raises(ValueError, match="fold_zfree"):
        _opt(cw_fold_apply=True, cw_lowp_gemms="fold_fp16,fold_rrestart")
    with pytest.raises(ValueError, match="alternatives"):
        _opt(cw_fold_apply=True, cw_lowp_gemms="fold_fp16,fold_zfree,fold_rrestart,fold_norestart")


def test_fold_zfree_compile_fullgraph():
    m, o = _opt(cw_fold_apply=True, cw_mfro_gram_resync=3,
                cw_lowp_gemms="fold_fp16,fold_zfree,sketch_fp16c,mfro_fp16c")
    o.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    for t in range(4):
        g = torch.Generator().manual_seed(t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        o.step()
    assert all(torch.isfinite(p).all() for p in m.parameters())


def test_mfro_refuses_fold_zfree():
    with pytest.raises(ValueError, match="fold_zfree"):
        _opt(cw_fold_apply=True, cw_lowp_gemms="fold_fp16,fold_zfree", cw_step_fuse="mfro")



# ── cw_lowp_gemms fold_2pass: neither z nor y formed (pass 1: a aᵀ and P; r x r msign -> Q; pass 2: Q a + Q V Uᵀ) ──

def test_msign_grams_in_return_q_equals_output_operand():
    """msign on a precomputed Gram returning Q_total gives Q y = the gram_corr call's output (restart in r x r space
    and none), A and B orientation."""
    g = torch.Generator().manual_seed(7)
    d, k = 40, 6
    for shape in ((3, 5, d), (3, d, 5)):
        left = shape[-1] != d
        a = torch.randn(*shape, generator=g)
        U = torch.randn(3, d, k, generator=g) / d ** 0.5
        C2 = -0.3 * torch.eye(k)
        X = a.transpose(-2, -1) if left else a
        P = X @ U
        V = P @ C2
        yX = X + V @ U.transpose(-2, -1)
        y = yX.transpose(-2, -1) if left else yX
        G = X @ X.transpose(-2, -1) + V @ P.transpose(-2, -1)
        for mode in ("r", "none"):
            want = msign_gram_shared((a,), 8, Ys=(y,), gram_corr=((V, P),), restart_mode=mode)[0]
            Q = msign_gram_shared((a,), 8, grams_in=[G], return_q=True, restart_mode=mode)[0]
            out = Q @ yX
            out = out.transpose(-2, -1) if left else out
            assert _rel(out, want) < 1e-5, _rel(out, want)
    with pytest.raises(ValueError, match="grams_in"):
        msign_gram_shared((a,), 8, grams_in=[G], return_q=True)            # restart_mode 'd'


_ZF = "fold_fp16,fold_zfree,fold_rrestart"


@pytest.mark.parametrize("state", ["compact", "fp32"])
def test_fold_2pass_matches_fold_zfree(state):
    """CPU (torch products, pass 2 as fold_zfree's arithmetic): 7 steps with refreshes equal the fold_zfree +
    fold_rrestart path to fp32 rounding."""
    m0, o0 = _run({"cw_fold_apply": True, "cw_lowp_gemms": _ZF, "lowrank_state": state})
    m1, o1 = _run({"cw_fold_apply": True, "cw_lowp_gemms": _ZF + ",fold_2pass", "lowrank_state": state})
    assert not o1._fold_zfree_kernel
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.isfinite(a).all() and _rel(a, b) < 1e-5, _rel(a, b)


def test_fold_2pass_with_mfro_and_refusals():
    """cw_step_fuse mfro accepts fold_zfree with fold_2pass (pass 2 writes W with D / s) and tracks the unfused rule
    to fp32 rounding; fold_2pass is refused without fold_fp16 + fold_zfree + fold_rrestart."""
    base = {"cw_fold_apply": True, "cw_lowp_gemms": _ZF + ",fold_2pass", "cw_mfro_gram_resync": 3}
    out = []
    for fuse in ("", "mfro"):
        m, o = _opt(**base, cw_step_fuse=fuse)
        for t in range(7):
            g = torch.Generator().manual_seed(1000 + t)
            for p in m.parameters():
                p.grad = torch.randn(p.shape, generator=g)
            o.step()
        out.append(m)
    for a, b in zip(out[1].parameters(), out[0].parameters()):
        assert torch.isfinite(a).all() and _rel(a, b) < 1e-4, _rel(a, b)
    for parts in ("fold_fp16,fold_zfree,fold_2pass", "fold_fp16,fold_2pass"):
        with pytest.raises(ValueError, match="fold_2pass|fold_zfree"):
            _opt(cw_fold_apply=True, cw_lowp_gemms=parts)


def test_fold_2pass_compile_fullgraph():
    m, o = _opt(cw_fold_apply=True, cw_mfro_gram_resync=3, cw_lowp_gemms=_ZF + ",fold_2pass,sketch_fp16c",
                cw_step_fuse="mfro")
    o.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    for t in range(4):
        g = torch.Generator().manual_seed(t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        o.step()
    assert all(torch.isfinite(p).all() for p in m.parameters())


def test_fold_x1_compile_matches_fold_2pass(monkeypatch):
    """cw_lowp_gemms fold_x1 (traced step: no amax pass, max|a| from pass 1's rows): 6 compiled steps give the same
    parameters and the same stored max|a| (the next step's scales) as fold_2pass to fp32 rounding (the compiled a can
    differ by an ulp where Inductor groups its kernels differently); refused without fold_2pass."""
    from lora_playground.kernels import fold_2pass as F2
    calls = []
    real = F2.pass1

    def spy(*a, **k):
        if k.get("rowmax") and not calls:     # once (a growing list would re-guard every step)
            calls.append(1)
        return real(*a, **k)
    monkeypatch.setattr(F2, "pass1", spy)
    out = []
    for parts in (_ZF + ",fold_2pass", _ZF + ",fold_2pass,fold_x1"):
        m, o = _opt(cw_fold_apply=True, cw_mfro_gram_resync=3, cw_lowp_gemms=parts, cw_step_fuse="mfro")
        o.enable_step_compile(mode="default", fullgraph=True, static_step=True)
        for t in range(6):
            g = torch.Generator().manual_seed(t)
            for p in m.parameters():
                p.grad = torch.randn(p.shape, generator=g)
            o.step()
        out.append((m, o))
    (m0, o0), (m1, o1) = out
    assert any(calls) and o0._fold_amax and o1._fold_amax.keys() == o0._fold_amax.keys()
    for k in o0._fold_amax:
        torch.testing.assert_close(o1._fold_amax[k], o0._fold_amax[k], rtol=1e-6, atol=0)
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.isfinite(a).all() and _rel(a, b) < 1e-6, _rel(a, b)
    with pytest.raises(ValueError, match="fold_x1"):
        _opt(cw_fold_apply=True, cw_lowp_gemms=_ZF + ",fold_x1")


# ── cw_step_fuse "mgram": the merged rule's per-side Grams in one kernel ────────────────────────────────────────

def test_mgram_matches_mfro():
    """CPU (the torch pair): 7 steps with refreshes and the running Grams, "mfro,mgram" tracks "mfro" to fp32
    rounding; mgram alone is refused."""
    base = {"cw_fold_apply": True, "cw_lowp_gemms": "fold_fp16,sketch_fp16c", "cw_mfro_gram_resync": 3}
    m0, _ = _run({**base, "cw_step_fuse": "mfro"})
    m1, o1 = _run({**base, "cw_step_fuse": "mfro,mgram"})
    assert o1.cw_step_fuse == "mfro,mgram"
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert _rel(a, b) < 1e-5
    with pytest.raises(ValueError, match="mgram"):
        _opt(**base, cw_step_fuse="mgram")
    with pytest.raises(ValueError, match="mgram_split"):
        _opt(**base, cw_step_fuse="mfro,mgram_split")
    m2, o2 = _run({**base, "cw_step_fuse": "mfro,mgram,mgram_split"})     # CPU: the torch pair, split unused
    assert o2.cw_step_fuse == "mfro,mgram,mgram_split"
    for a, b in zip(m2.parameters(), m1.parameters()):
        assert torch.equal(a, b)


def test_mgram16_cpu_tracks_mgram():
    """CPU (the fp16-rounded torch pair, `pair16_ref`): "mgram16" tracks "mgram" to fp16 operand rounding over 7 steps
    with refreshes and the running Grams, its W-scale buffers are created and finite, and mgram16 alone is refused.
    A compiled (fullgraph, static) run uses the stale ||W||_F scale and stays finite and close to the eager run."""
    base = {"cw_fold_apply": True, "cw_lowp_gemms": "fold_fp16,sketch_fp16c", "cw_mfro_gram_resync": 3}
    m0, _ = _run({**base, "cw_step_fuse": "mfro,mgram"})
    m1, o1 = _run({**base, "cw_step_fuse": "mfro,mgram,mgram16"})
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.isfinite(a).all() and _rel(a, b) < 5e-3, _rel(a, b)
    keys = [k for k in o1._fold_amax if k[1] in ("mgA", "mgB")]
    assert len(keys) >= 2 and all(torch.isfinite(o1._fold_amax[k]).all() for k in keys)
    with pytest.raises(ValueError, match="mgram16"):
        _opt(**base, cw_step_fuse="mfro,mgram16")
    m2, o2 = _opt(**{**base, "cw_step_fuse": "mfro,mgram,mgram16"})
    o2.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    for t in range(7):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m2.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        o2.step()
    for a, b in zip(m2.parameters(), m1.parameters()):
        assert torch.isfinite(a).all() and _rel(a, b) < 5e-3, _rel(a, b)


def test_mgram16w_cpu_tracks_mgram():
    """CPU: "mgram16w" (fold_2pass's pass 2 writes W in fp16 with a per-pair power-of-two scale) tracks the fp32-W
    path to fp16 rounding, eager and compiled (fullgraph, static: the stale ||W||_F scale); refused without
    mgram16 or fold_2pass."""
    base = {"cw_fold_apply": True, "cw_mfro_gram_resync": 3, "cw_lowp_gemms": _ZF + ",fold_2pass,sketch_fp16c"}
    m0, _ = _run({**base, "cw_step_fuse": "mfro,mgram"})
    m1, _ = _run({**base, "cw_step_fuse": "mfro,mgram,mgram16,mgram16w"})
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.isfinite(a).all() and _rel(a, b) < 5e-3, _rel(a, b)
    m2, o2 = _opt(**{**base, "cw_step_fuse": "mfro,mgram,mgram16,mgram16w"})
    o2.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    for t in range(7):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m2.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        o2.step()
    for a, b in zip(m2.parameters(), m1.parameters()):
        assert torch.isfinite(a).all() and _rel(a, b) < 5e-3, _rel(a, b)
    with pytest.raises(ValueError, match="mgram16w"):
        _opt(**base, cw_step_fuse="mfro,mgram,mgram16w")
    with pytest.raises(ValueError, match="mgram16w"):
        _opt(cw_fold_apply=True, cw_lowp_gemms="fold_fp16,sketch_fp16c", cw_step_fuse="mfro,mgram,mgram16,mgram16w")
    for part in ("pass2_fp16x3", "pass2_fp16x2"):
        with pytest.raises(ValueError, match=part):
            _opt(cw_fold_apply=True, cw_lowp_gemms="fold_fp16,sketch_fp16c", cw_step_fuse=part)
        _opt(**base, cw_step_fuse=part)


def test_mgram_split_choice():
    """_mgram_split: the slice count that best fills the last wave (188 SMs, 128 tiles, r = k = 256: 7 active
    tiles per pair and slice), slices >= 1024 columns, ties to fewer slices; no SM count -> 1."""
    from lora_playground.optim import LowRankCurvatureWhitenLoRA as L
    got = {(n, d): L._mgram_split(n, 256, 256, d, 128, 188)
           for n, d in [(32, 2048), (16, 8192), (32, 512), (32, 8192), (16, 2048)]}
    assert got == {(32, 2048): 2, (16, 8192): 3, (32, 512): 1, (32, 8192): 4, (16, 2048): 1}
    assert L._mgram_split(32, 256, 256, 8192, 128, 0) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU kernel")
@pytest.mark.parametrize("with_state,fp16", [(False, False), (True, False), (False, True), (True, True)])
def test_gpu_mgram_wgram_kernel(with_state, fp16):
    """The one-kernel Gram pair (fold_2pass.pass1, TF32; or mgram16's fp16-operand pair16 with per-pair power-of-two
    scales, given per side as a tuple) in merged_fro_step_wgram: updates, s and the advanced running Grams agree with
    the torch products (fp32 reference) to TF32 accuracy; B's (n, d, r) W read in place."""
    from lora_playground.kernels import fold_2pass as F2, mgram16 as M16, triton_dot_ok
    from lora_playground.optim import merged_fro_step_wgram
    if not triton_dot_ok():
        pytest.skip("tl.dot does not compile here")
    g = torch.Generator(device="cuda").manual_seed(0)
    n, r, din, dout = 3, 128, 1000, 700
    A = torch.randn(n, r, din, device="cuda", generator=g) * 0.02
    B = torch.randn(n, dout, r, device="cuda", generator=g) * 0.02
    WA = torch.randn(n, r, din, device="cuda", generator=g)
    WB = torch.randn(n, dout, r, device="cuda", generator=g)
    mk = lambda: (None if not with_state else {"BtB": B.transpose(-2, -1) @ B, "AAt": A @ A.transpose(-2, -1)})
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        s0, s1 = mk(), mk()
        dA0, dB0, sc0, _ = merged_fro_step_wgram(A, B, WA, WB, 0.1, 2.0, 4.0, state=s0)
        sc = lambda x: torch.exp2(8 - torch.ceil(torch.log2(x.square().sum((-2, -1)).sqrt())))
        p16 = lambda X, U: M16.pair16(X, U, sc(X), sc(U), kernel=True, split=2)
        gp = (p16, p16) if fp16 else (lambda X, U: F2.pass1(X, U, kernel=True, precision="tf32", BM=128,
                                                            num_warps=8))
        dA1, dB1, sc1, _ = merged_fro_step_wgram(A, B, WA, WB, 0.1, 2.0, 4.0, state=s1, gram_pair=gp)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    assert _rel(sc1, sc0) < 2e-3
    assert _rel(dA1, dA0) < 2e-3 and _rel(dB1, dB0) < 2e-3
    if with_state:
        for k in ("BtB", "AAt"):
            assert _rel(s1[k], s0[k]) < 2e-3
def test_fp16k_grams_in_return_q_close_to_fp64():
    """msign_precision fp16k on a precomputed Gram (fold_2pass): Q_total y against the fp64 run of the same iteration
    (grams_in, restart in r x r space), within the fp16k bar of tests/test_kernels_gram_polar.py (5e-3 with Ys).
    Gram condition ~1e6, A and B orientation."""
    from tests.test_msign_shared import _mats
    g = torch.Generator().manual_seed(11)
    d, k = 96, 6
    for left in (False, True):
        X = _mats(n=4, r=16, d=d, kappa=1e3) * 1e-3                              # (4, 16, d), cond(X Xᵀ) ~1e6
        U = torch.linalg.qr(torch.randn(4, d, k, generator=g))[0]
        C2 = -0.3 * torch.eye(k)
        P = X @ U
        V = P @ C2
        yX = X + V @ U.transpose(-2, -1)
        G = X @ X.transpose(-2, -1) + V @ P.transpose(-2, -1)
        a = X.transpose(-2, -1) if left else X
        from lora_playground.optim import _polar_express_gram_multi
        want = _polar_express_gram_multi([a.double()], nsteps=8, dtype=torch.float64, gram_norm_eps=1e-8,
                                         grams_in=[G.double()], return_q=True, restart_mode="r")[0]
        want = want @ yX.double()
        q32 = msign_gram_shared((a,), 8, grams_in=[G], return_q=True, restart_mode="r")[0]
        q16 = msign_gram_shared((a,), 8, "fp16k", grams_in=[G], return_q=True, restart_mode="r")[0]
        assert q16.dtype == torch.float32 and q16.shape == q32.shape
        e16 = max(_rel((q16 @ yX).double()[i], want[i]) for i in range(4))
        assert e16 < 5e-3, e16
    with pytest.raises(ValueError, match="grams_in"):
        msign_gram_shared((a,), 8, "fp16k", grams_in=[G], return_q=True)          # restart_mode 'd'


def test_fold_2pass_fp16k_close_to_fp32():
    """fold_2pass with msign_precision fp16k (accepted with fold_zfree only through fold_2pass) tracks the fp32 msign
    over 7 steps with refreshes; fold_zfree alone still refuses fp16k."""
    base = {"cw_fold_apply": True, "cw_lowp_gemms": _ZF + ",fold_2pass", "cw_mfro_gram_resync": 3,
            "cw_step_fuse": "mfro"}
    m0, _ = _run(base)
    m1, o1 = _run({**base, "msign_precision": "fp16k"})
    assert o1.msign_precision == "fp16k"
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.isfinite(a).all() and _rel(a, b) < 5e-3, _rel(a, b)
    with pytest.raises(ValueError, match="fold_zfree"):
        _opt(cw_fold_apply=True, cw_lowp_gemms=_ZF, msign_precision="fp16k")


def test_mfro_s_dump_reproduces_s_and_lags(tmp_path, monkeypatch):
    """LORA_DUMP_MFRO_S: the dumped terms reproduce the rule's s; the lagged t1, t2 equal the fresh ones at the
    lag's own recompute step t0 and point at the last multiple of m; the update is bitwise the undumped one."""
    import json
    path = tmp_path / "mfro.jsonl"
    m0, _ = _run({})
    monkeypatch.setenv("LORA_DUMP_MFRO_S", str(path))
    m1, _ = _run({})
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(p0, p1)
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    assert len({r["step"] for r in recs}) == 7 and all(len(r["s"]) == len(r["pairs"]) for r in recs)
    assert sorted(i for r in recs if r["step"] == recs[0]["step"] for i in r["pairs"]) == list(range(len(_opt()[1].pairs)))
    for r in recs:
        assert torch.allclose(torch.tensor(r["s"]), torch.tensor(r["s_check"]), rtol=1e-4)
        for k, lg in r["lag"].items():
            mm = int(k)
            assert lg["t0"] == r["step"] - (r["step"] % mm) or lg["t0"] == recs[0]["step"]
            if lg["t0"] == r["step"]:
                assert lg["t1"] == r["t1"] and lg["t2"] == r["t2"]
        # ||M||² = t1 + t2 + 2 t3 and the Hutchinson variance identity's ingredients are finite and consistent:
        # tr((MᵀM)²) >= ||M||⁴ / rank bound >= 0, and <= ||M||⁴ (Frobenius of a PSD matrix <= its trace²)
        sq = torch.tensor(r["t1"]) + torch.tensor(r["t2"]) + 2 * torch.tensor(r["t3"])
        assert (torch.tensor(r["trMM2"]) <= sq.square() * (1 + 1e-4)).all()
        assert set(r["hutch"]) == {"4", "8", "16"}


def test_hutchinson_variance_identity_from_grams():
    """||MᵀM||_F² = tr((G_L G_R)²) for M = B dA + dB A, G_L = [B dB]ᵀ[B dB], G_R = [dA; A][dA; A]ᵀ."""
    g = torch.Generator().manual_seed(0)
    A, dA = torch.randn(4, 30, generator=g, dtype=torch.float64), torch.randn(4, 30, generator=g, dtype=torch.float64)
    B, dB = torch.randn(20, 4, generator=g, dtype=torch.float64), torch.randn(20, 4, generator=g, dtype=torch.float64)
    M = B @ dA + dB @ A
    L, R = torch.cat([B, dB], 1), torch.cat([dA, A], 0)
    X = (L.T @ L) @ (R @ R.T)
    assert torch.allclose((M.T @ M).square().sum(), (X * X.T).sum())
    assert torch.allclose(M.square().sum(), X.trace())


# ── cw_step_fuse "fcore": the fold's R̂^-1 core kept between refreshes ──────────────────────────────────────────────

_FC_CASES = [{"lowrank_refresh_core": "ns", "lowrank_state": "compact"},
             {"lowrank_refresh_core": "ns", "lowrank_state": "fp32"},
             {"lowrank_refresh_core": "eigh", "lowrank_state": "compact"},
             {"lowrank_refresh_core": "eigh", "lowrank_state": "fp32", "lowrank_dside_power": 0.5}]


def _fcore_matches_per_step(o):
    for s in o._lr_store.values():
        assert torch.equal(s["Fsq"], o._fold_core(s))


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("case", range(len(_FC_CASES)))
def test_fcore_bitwise_over_refreshes(case, compiled):
    """The stored C2 is the per-step expression's value after every step, including the steps right after a refresh
    (every 3 steps, 8 steps), so the trajectory is bitwise unchanged, eager and compiled."""
    kw = {"cw_fold_apply": True, "cw_lowp_gemms": _ZF + ",fold_2pass", **_FC_CASES[case]}

    def run(fuse):
        m, o = _opt(**kw, cw_step_fuse=fuse)
        if compiled:
            torch._dynamo.reset()
            o.enable_step_compile(mode="default", fullgraph=True, static_step=True)
        for t in range(8):
            g = torch.Generator().manual_seed(1000 + t)
            for p in m.parameters():
                p.grad = torch.randn(p.shape, generator=g)
            o.step()
            if fuse:
                o._fcore_sync()          # what the next step's start does: the core of the post-refresh state
                _fcore_matches_per_step(o)
        return m, o
    m0, _ = run("")
    m1, o1 = run("fcore")
    assert o1._fcore_on and o1.cw_step_fuse == "fcore"
    assert all(int(s["nref"].max()) >= 2 for s in o1._lr_store.values())       # refreshes happened
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.equal(a, b)


def test_fcore_marks_dirty_on_every_state_write():
    """Each writer of U / K / Kc / Kh leaves the stored C2 to be re-formed: a forced refresh (`_set_U`, then the
    core writes) and the ns core's eigh-checkpoint conversion (`_core_after_load`)."""
    m, o = _opt(cw_fold_apply=True, cw_lowp_gemms=_ZF + ",fold_2pass", lowrank_refresh_core="ns",
                cw_step_fuse="fcore", lowrank_refresh_every=1000)
    for t in range(2):
        g = torch.Generator().manual_seed(t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        o.step()
    assert not o._fcore_dirty
    o._lowrank_refresh(force=True)
    assert o._fcore_dirty
    o._fcore_sync()
    _fcore_matches_per_step(o)
    assert not o._fcore_dirty
    o._core_after_load()
    assert o._fcore_dirty


def test_fcore_refused_off_config():
    with pytest.raises(ValueError, match="fcore"):
        _opt(cw_step_fuse="fcore")                                                  # no fold
    with pytest.raises(ValueError, match="fcore"):
        _opt(cw_fold_apply=True, cw_step_fuse="fcore", lowrank_live_spectrum=True, lowrank_refresh_core="eigh")


def test_fcore_checkpoint_round_trip(tmp_path):
    """C2 is not checkpointed: a resume re-forms it from the loaded U, Kh and continues bitwise, and equals an
    uninterrupted run without fcore."""
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper, _step_once, _ToyModel

    def make(model, fuse="fcore"):
        return build_optimizer(model, optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", cw_merged_fro=True, lowrank_rank=2,
                               lowrank_oversample=1, lowrank_refresh_every=4, lowrank_state="compact",
                               lowrank_refresh_core="ns", polar_method="polar_express", muon_ns_steps=8,
                               cw_fold_apply=True, cw_lowp_gemms=_ZF + ",fold_2pass", cw_step_fuse=fuse)

    def init(model):
        for p in model.parameters():
            nn.init.normal_(p, std=0.3)
        return model
    x, y = torch.randn(2, 8), torch.randn(2, 8)
    torch.manual_seed(0)
    src_model = _PeftLikeWrapper(init(_ToyModel()))
    src = make(src_model.inner)
    torch.manual_seed(0)
    ref_model = _PeftLikeWrapper(init(_ToyModel()))
    ref = make(ref_model.inner, fuse="")
    for _ in range(6):
        _step_once(src_model.inner, src, x, y)
        _step_once(ref_model.inner, ref, x, y)
    assert any(int(s["nref"].max()) > 0 for s in src._lr_store.values())
    ckpt = ckpt_dir_for_step(tmp_path / "fcore", step=6)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=6,
                    total_tokens=1, resume_segment=0, cfg_snapshot={"command": "test"})
    keys = {k for st in src.state_dict()["state"].values() for k in st}
    assert not any("Fsq" in k for k in keys), keys               # the core is not serialized
    torch.manual_seed(99)
    dst_model = _PeftLikeWrapper(init(_ToyModel()))
    dst = make(dst_model.inner)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    _equal_state(src, dst)
    assert dst._fcore_dirty
    for _ in range(6):
        _step_once(src_model.inner, src, x, y)
        _step_once(dst_model.inner, dst, x, y)
        _step_once(ref_model.inner, ref, x, y)
    dst._fcore_sync()                # a refresh may have ended the last step: the next step's start re-forms C2
    _fcore_matches_per_step(dst)
    for a, b, c in zip(src_model.inner.parameters(), dst_model.inner.parameters(), ref_model.inner.parameters()):
        assert torch.equal(a, b) and torch.equal(a, c)


def test_restart_h2_refused_off_config():
    with pytest.raises(ValueError, match="restart_h2"):
        _opt(cw_fold_apply=True, cw_lowp_gemms=_ZF + ",fold_2pass,restart_h2")       # fp32 msign
    with pytest.raises(ValueError, match="restart_h2"):
        _opt(cw_lowp_gemms="restart_h2")                                             # no fold
    m, o = _opt(cw_fold_apply=True, cw_lowp_gemms=_ZF + ",fold_2pass,restart_h2", msign_precision="fp16k")
    assert "restart_h2" in o.cw_lowp_gemms

# ── cw_mfro_s_every ─────────────────────────────────────────────────────────────────────────────────────────

def test_mfro_s_every_1_bitwise():
    m0, _ = _run({"cw_fold_apply": True, "cw_mfro_gram_resync": 3})
    m1, o1 = _run({"cw_fold_apply": True, "cw_mfro_gram_resync": 3, "cw_mfro_s_every": 1})
    assert o1.cw_mfro_s_every == 1 and not o1._mfro_s
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert torch.equal(a, b)


@pytest.mark.parametrize("fuse", ["", "mfro"])
def test_mfro_s_every_reuses_s_over_lr(tmp_path, monkeypatch, fuse):
    """m = 3: recompute steps (t % 3 == 0, and step 1) take the rule's s (= s_check, the fresh s from exact
    Grams); reuse steps take s_last / lr_last * lr_t (s_check there is the fresh s the reuse replaces). Running
    Grams re-formed every step here: with a longer resync they lag by the reuse steps' increments (by design)."""
    import json
    path = tmp_path / "mfro.jsonl"
    monkeypatch.setenv("LORA_DUMP_MFRO_S", str(path))
    kw = {"cw_fold_apply": True, "cw_mfro_gram_resync": 1, "cw_mfro_s_every": 3}
    if fuse:
        kw["cw_step_fuse"] = fuse
    _run(kw, steps=7)
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    by = {}
    for r in recs:
        for j, p in enumerate(r["pairs"]):
            by.setdefault(p, {})[r["step"]] = (r["s"][j], r["s_check"][j], r["lr"])
    for p, d in by.items():
        last = None
        for t in sorted(d):
            s, sc, lr = d[t]
            if t == 1 or t % 3 == 0:
                assert abs(s / sc - 1) < 1e-4, (p, t, s, sc)
                last = s / lr
            else:
                assert abs(s - last * lr) <= 1e-6 * abs(s), (p, t)
                assert abs(s / sc - 1) < 0.5          # a lagged s, same scale
    assert any(abs(d[t][0] / d[t][1] - 1) > 1e-6 for d in by.values() for t in d if t % 3)   # reuse is live


def test_mfro_s_every_compiled_matches_eager():
    """The host-side reuse flag gives the traced step two variants (fullgraph: no break); compiled == eager to
    fp32 rounding over recompute and reuse steps."""
    kw = {"cw_fold_apply": True, "cw_mfro_gram_resync": 3, "cw_mfro_s_every": 2}
    m0, _ = _run(kw, steps=6)
    m1, o1 = _opt(**kw)
    o1.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    for t in range(6):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m1.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        o1.step()
    for a, b in zip(m1.parameters(), m0.parameters()):
        assert _rel(a, b) < 1e-5, _rel(a, b)


def test_mfro_s_every_refused_off_config():
    with pytest.raises(ValueError, match="cw_mfro_s_every"):
        _opt(cw_mfro_s_every=-1)
