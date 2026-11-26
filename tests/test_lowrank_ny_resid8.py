"""lowrank_ny_store="resid8" (LowRankCurvatureWhitenLoRA, polon configuration, compact state, CPU).

Checked:
  * "dense" is bitwise the step without the option;
  * storage: fp32 core Nyc (n, k, l), int8 residual Nyq + fp32 scales Nys, no dense Ny; checkpointed names lrNy{q,s,c};
  * _ny_set / _ny_get: a sketch inside span(U) round-trips to fp32 precision (residual ~0); a general one to within
    the int8 step of its residual;
  * _ny_ema arithmetic: core updated exactly, C <- cb C + (1 - cb) Uᵀ inc; decoded Ny = cb Ny + (1 - cb) inc to within
    the int8 step of the new residual;
  * training through refreshes tracks the dense (bf16 Ny) run closely and stays finite; compiled = eager.
"""
import torch

from tests.test_fold_mfro_state import _opt
from tests.test_lowrank_sketch_stride import _grads

KW = dict(lowrank_refresh_every=3)


def _run(o, m, t0, t1):
    for t in range(t0, t1):
        _grads(m, t); o.step()


def test_dense_is_bitwise_default():
    m0, o0 = _opt(**KW)
    m1, o1 = _opt(**KW, lowrank_ny_store="dense")
    _run(o0, m0, 1, 8); _run(o1, m1, 1, 8)
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)


def test_storage_layout():
    m, o = _opt(**KW, lowrank_ny_store="resid8")
    for (gkey, side), s in o._lr_store.items():
        assert "Ny" not in s
        n, d, ell = o._ny_dims(s)
        k = s["K"].shape[1]
        assert s["Nyc"].shape == (n, k, ell) and s["Nyc"].dtype == torch.float32
        assert s["Nyq"].dtype == torch.int8 and s["Nyq"].shape[0] == n and s["Nyq"].shape[2] == ell
    names = {k for st in o.pair_state.values() for k in st if k.startswith("lrNy")}
    assert names and all(k[:5] in ("lrNyq", "lrNys", "lrNyc") for k in names)


def test_set_get_roundtrip():
    m, o = _opt(**KW, lowrank_ny_store="resid8")
    _run(o, m, 1, 5)                                     # U estimated (refresh at 3)
    g = torch.Generator().manual_seed(0)
    for s in o._lr_store.values():
        U = o._U(s)
        n, d, ell = o._ny_dims(s)
        k = U.shape[-1]
        inside = U @ torch.randn(n, k, ell, generator=g)
        o._ny_set(s, inside)
        assert torch.allclose(o._ny_get(s), inside, atol=1e-5, rtol=1e-4)
        Y = torch.randn(n, d, ell, generator=g)
        o._ny_set(s, Y)
        R = Y - U @ (U.transpose(-2, -1) @ Y)
        step = R.abs().amax() / 127
        assert (o._ny_get(s) - Y).abs().max() <= step * 0.51 + 1e-6


def test_ema_arithmetic():
    m, o = _opt(**KW, lowrank_ny_store="resid8")
    _run(o, m, 1, 5)
    g = torch.Generator().manual_seed(1)
    cb = 0.9
    for s in o._lr_store.values():
        U = o._U(s)
        n, d, ell = o._ny_dims(s)
        Y0 = o._ny_get(s).clone()
        C0 = s["Nyc"].clone()
        inc = torch.randn(n, d, ell, generator=g)
        o._ny_ema(s, inc, cb)
        assert torch.allclose(s["Nyc"], cb * C0 + (1 - cb) * U.transpose(-2, -1) @ inc, atol=1e-5, rtol=1e-5)
        want = cb * Y0 + (1 - cb) * inc
        R = want - U @ s["Nyc"]
        assert (o._ny_get(s) - want).abs().max() <= R.abs().amax() / 127 * 0.51 + 1e-6


def test_trains_close_to_dense():
    md, od = _opt(**KW)
    mr, orr = _opt(**KW, lowrank_ny_store="resid8")
    _run(od, md, 1, 10); _run(orr, mr, 1, 10)
    assert all(torch.isfinite(p).all() for p in mr.parameters())
    rel = max(((a - b).norm() / b.norm()).item() for a, b in zip(mr.parameters(), md.parameters()))
    assert 0 < rel < 0.02, rel


def test_compiled_matches_eager():
    me, oe = _opt(**KW, lowrank_ny_store="resid8", lowrank_probe="rademacher")
    mc, oc = _opt(**KW, lowrank_ny_store="resid8", lowrank_probe="rademacher")
    oc.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    _run(oe, me, 1, 8); _run(oc, mc, 1, 8)
    for a, b in zip(me.parameters(), mc.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_resid4_levels_and_roundtrip():
    m, o = _opt(**KW, lowrank_ny_store="resid4")
    _run(o, m, 1, 5)
    g = torch.Generator().manual_seed(2)
    for s in o._lr_store.values():
        assert s["Nyq"].abs().max() <= 7
        U = o._U(s)
        n, d, ell = o._ny_dims(s)
        Y = torch.randn(n, d, ell, generator=g)
        o._ny_set(s, Y)
        assert s["Nyq"].abs().max() <= 7
        R = Y - U @ (U.transpose(-2, -1) @ Y)
        assert (o._ny_get(s) - Y).abs().max() <= R.abs().amax() / 7 * 0.51 + 1e-6


def test_resid4_with_u4_trains_and_compiles():
    kw = dict(**KW, lowrank_ny_store="resid4", lowrank_u_bits=4, lowrank_probe="rademacher")
    md, od = _opt(**KW)
    me, oe = _opt(**kw)
    mc, oc = _opt(**kw)
    oc.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    _run(od, md, 1, 10); _run(oe, me, 1, 10); _run(oc, mc, 1, 10)
    assert all(torch.isfinite(p).all() for p in me.parameters())
    rel = max(((a - b).norm() / b.norm()).item() for a, b in zip(me.parameters(), md.parameters()))
    assert 0 < rel < 0.05, rel
    for a, b in zip(me.parameters(), mc.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
