"""lowrank_sketch_stride (LowRankCurvatureWhitenLoRA, polon configuration, CPU).

Checked:
  * stride 1 is bitwise the step without the option (parameters and every stored tensor);
  * stride 2, no refresh in the window: the parameter trajectory and the diagonal Q / P EMA are bitwise the stride-1
    run's (Ny is read only by a refresh); Ny changes only on even steps, and equals a torch reference
    Ny <- cb² Ny + (1 - cb²) inc_t on even t, where inc_t is the stride-1 run's per-step increment;
  * stride 2 through refreshes and under the compiled static step: finite, and the compiled step tracks eager;
  * sketch_batched under stride 2 flushes with the strided decay (equal to the unbatched stride-2 Ny up to bf16).
"""
import pytest
import torch

from tests.test_fold_mfro_state import _opt

CB = 0.9


def _grads(m, t):
    g = torch.Generator().manual_seed(1000 + t)
    for p in m.parameters():
        p.grad = torch.randn(p.shape, generator=g)


def _ny(o):
    return {k: s["Ny"].detach().clone() for k, s in o._lr_store.items()}


def _qp(o):
    return [(st["Q"].clone(), st["P"].clone()) for st in o.pair_state.values() if "Q" in st]


def _trace(o, m, steps):
    nys, qps = [_ny(o)], []
    for t in range(1, steps + 1):
        _grads(m, t)
        o.step()
        nys.append(_ny(o))
        qps.append(_qp(o))
    return nys, qps


def _state_tensors(o):
    out = {}
    for i, st in o.pair_state.items():
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                out[f"p{i}.{k}"] = v
    for key, s in o._lr_store.items():
        for k, v in s.items():
            if isinstance(v, torch.Tensor):
                out[f"{key}.{k}"] = v
    return out


@pytest.mark.parametrize("state", ["fp32", "compact"])
def test_stride1_is_bitwise_default(state):
    kw = dict(lowrank_state=state, lowrank_refresh_every=3, curvature_beta=CB)
    m0, o0 = _opt(**kw)
    m1, o1 = _opt(**kw, lowrank_sketch_stride=1)
    _trace(o0, m0, 7)
    _trace(o1, m1, 7)
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)
    s0, s1 = _state_tensors(o0), _state_tensors(o1)
    assert s0.keys() == s1.keys()
    for k in s0:
        assert torch.equal(s0[k], s1[k]), k


def test_stride2_updates_ny_on_even_steps_with_cb_squared():
    steps = 6
    kw = dict(lowrank_state="fp32", lowrank_refresh_every=10 ** 6, curvature_beta=CB)
    m1, o1 = _opt(**kw)
    m2, o2 = _opt(**kw, lowrank_sketch_stride=2)
    ny1, qp1 = _trace(o1, m1, steps)
    ny2, qp2 = _trace(o2, m2, steps)
    # Ny is read only at a refresh, so the trajectories and the diagonal EMA are identical
    for a, b in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(a, b)
    for x, y in zip(qp1, qp2):
        for (q1, p1), (q2, p2) in zip(x, y):
            assert torch.equal(q1, q2) and torch.equal(p1, p2)
    for key in ny1[0]:
        ref = ny1[0][key].double()
        assert ny1[steps][key].abs().max() > 0
        for t in range(1, steps + 1):
            inc = (ny1[t][key].double() - CB * ny1[t - 1][key].double()) / (1.0 - CB)
            if t % 2 == 0:
                ref = CB ** 2 * ref + (1.0 - CB ** 2) * inc
                assert not torch.equal(ny2[t][key], ny2[t - 1][key]), (key, t)
            else:
                assert torch.equal(ny2[t][key], ny2[t - 1][key]), (key, t)
            err = ((ny2[t][key].double() - ref).norm() / ref.norm().clamp_min(1e-30)).item()
            assert err < 1e-5, (key, t, err)


def test_stride2_through_refreshes_finite_and_moves():
    kw = dict(lowrank_state="compact", lowrank_refresh_every=4, curvature_beta=CB)
    m1, o1 = _opt(**kw)
    m2, o2 = _opt(**kw, lowrank_sketch_stride=2)
    _trace(o1, m1, 9)
    _trace(o2, m2, 9)
    diff = 0.0
    for a, b in zip(m1.parameters(), m2.parameters()):
        assert torch.isfinite(b).all()
        diff += (a - b).norm().item()
    assert diff > 0          # the refreshes read a different Ny


def test_stride2_compiled_static_step_tracks_eager():
    kw = dict(lowrank_state="compact", lowrank_refresh_every=4, curvature_beta=CB, lowrank_sketch_stride=2)
    m0, o0 = _opt(**kw)
    m1, o1 = _opt(**kw)
    o1.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    _trace(o0, m0, 9)
    ny, _ = _trace(o1, m1, 9)
    for t in range(1, 10):       # the traced body gated by the host bool: Ny still only moves on even steps
        for key in ny[t]:
            assert torch.equal(ny[t][key], ny[t - 1][key]) == (t % 2 == 1), (key, t)
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.isfinite(b).all()
        assert ((a - b).norm() / a.norm()).item() < 1e-4


def test_stride2_batched_flush_uses_strided_decay():
    kw = dict(cw_fold_apply=True, lowrank_state="fp32", lowrank_refresh_every=50, curvature_beta=CB,
              lowrank_sketch_stride=2)
    m0, o0 = _opt(**kw)
    m1, o1 = _opt(**kw, cw_lowp_gemms="sketch_batched")
    _trace(o0, m0, 6)
    _trace(o1, m1, 6)
    assert o1._sk_pending == 3          # steps 2, 4, 6 staged
    o1.before_checkpoint_save()
    assert o1._sk_pending == 0
    for s0, s1 in zip(o0._lr_store.values(), o1._lr_store.values()):
        assert s0["Ny"].abs().max() > 0
        assert ((s1["Ny"] - s0["Ny"]).norm() / s0["Ny"].norm()).item() < 1e-2


def test_stride_validation():
    with pytest.raises(ValueError, match="lowrank_sketch_stride"):
        _opt(lowrank_sketch_stride=0)


# ── resume with a smaller lowrank_oversample ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("state", ["compact", "fp32"])
def test_resume_with_smaller_oversample_slices_the_sketch(tmp_path, state):
    """A checkpoint written at p = 4 resumed at p = 2: Ny is the checkpoint's first k + 2 columns, the probe G is
    the first 2 of the checkpoint's 4 columns (stored or regenerated), and training continues through a refresh."""
    from torch import nn
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from lora_playground.optim import build_optimizer
    from tests.test_checkpoint import _PeftLikeWrapper, _step_once, _ToyModel

    def make(model, p):
        return build_optimizer(model, optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", cw_merged_fro=True, lowrank_rank=2,
                               lowrank_oversample=p, lowrank_refresh_every=4, lowrank_state=state,
                               polar_method="polar_express", muon_ns_steps=8)

    def init(model):
        for p in model.parameters():
            nn.init.normal_(p, std=0.3)
        return model
    x, y = torch.randn(2, 16), torch.randn(2, 16)
    torch.manual_seed(0)
    src_model = _PeftLikeWrapper(init(_ToyModel(d=16)))
    src = make(src_model.inner, 4)
    for _ in range(6):               # a refresh at step 4: G regenerated at gstep 4
        _step_once(src_model.inner, src, x, y)
    ckpt = ckpt_dir_for_step(tmp_path / "os", step=6)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=6,
                    total_tokens=1, resume_segment=0, cfg_snapshot={"command": "test"})
    torch.manual_seed(99)
    dst_model = _PeftLikeWrapper(init(_ToyModel(d=16)))
    dst = make(dst_model.inner, 2)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    assert dst._probe_draw_p == 4
    for (key, s0), (_, s1) in zip(src._lr_store.items(), dst._lr_store.items()):
        k = s0["K"].shape[1]
        n = s0["Ny"].shape[0]
        assert s1["Ny"].shape[-1] == k + 2
        assert torch.equal(s1["Ny"], s0["Ny"][..., :k + 2]), key
        side = key[1]
        ptrs = {s0["Ny"][j].data_ptr(): j for j in range(n)}
        idxs = sorted((i for i in range(len(src.pairs)) if src.pair_state[i][f"lrNy_{side}"].data_ptr() in ptrs),
                      key=lambda i: ptrs[src.pair_state[i][f"lrNy_{side}"].data_ptr()])
        assert len(idxs) == n
        G0, G1 = src._G(s0, idxs, side), dst._G(s1, idxs, side)
        torch.testing.assert_close(G1, G0[..., :2], rtol=1e-6, atol=1e-7)
    for _ in range(4):               # through the step-8 refresh with the regenerated 2-column probe
        _step_once(dst_model.inner, dst, x, y)
    assert all(torch.isfinite(p).all() for p in dst_model.parameters())
    for s in dst._lr_store.values():
        assert torch.isfinite(s["Ny"].float()).all() and s["Ny"].shape[-1] == s["K"].shape[1] + 2


def test_fresh_run_never_sets_the_probe_draw():
    """Without a shape change on load the hook is never consulted: _probe_draw_p stays unset (fresh runs unchanged)."""
    _, o = _opt(lowrank_state="compact")
    assert getattr(o, "_probe_draw_p", None) is None
