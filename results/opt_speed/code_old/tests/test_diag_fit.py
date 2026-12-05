"""lowrank_diag_fit: the d-side diagonal D0 exp(θ d1) of LowRankCurvatureWhitenLoRA, θ one scalar per side fitted by
the forward estimate of the rank part refit at θ from the sketch as it stood at the refresh (the replay's d1_nm,
scripts/diag/dmm_dirs.py). CPU, tiny tensors; float64 only as reference."""
import json

import pytest
import torch
from torch import nn

from lora_playground import metric_conditions as mc
from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_dense_ref import _force, _members, _opt, _run
from tests.test_lowrank_refresh_cholqr import PROD, Lora, Tiny
from tests.test_lowrank_sketch_stride import _state_tensors

D, R, K = 64, 16, 6
SNAP = ("dgp", "dgok", "dgUf", "dgMf", "dgDw", "dgraw", "dgmU")       # store only, not checkpointed


def _dg(**kw):
    return _opt(dense=False, **{**dict(cw_merged_fro=True, lowrank_level_fit=True, lowrank_select="top",
                                       lowrank_diag_fit=True), **kw})


class _One(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = Lora(D, D, R)


def _one(diag_fit, every=90):
    torch.manual_seed(0)
    m = _One()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    return m, LR(m, lr=1e-3, **PROD, lowrank_rank=K, lowrank_oversample=8, lowrank_probe="rademacher",
                 precond="one-sided", lowrank_refresh_every=every, lowrank_state="fp32", lowrank_level_fit=True,
                 lowrank_select="top", cw_merged_fro=True, lowrank_diag_fit=diag_fit)


def _planted(seed=0):
    """T = S^1/2 (I + V (Λ - I) Vᵀ) S^1/2 with V supported on 3/8 of the coordinates: the family holds T exactly at
    D = S, but polon's D0 = diag T = S (1 + Σ_i (Λ_i - 1) V_ji²) is inflated on the high-leverage coordinates, where
    the leftover variance h of its fit is low. The mismatch log(S / D0) is along d1 = log h with coefficient near 1."""
    g = torch.Generator().manual_seed(seed)
    n1 = 3 * D // 8
    V = torch.zeros(D, K, dtype=torch.float64)
    V[:n1] = torch.linalg.qr(torch.randn(n1, K, generator=g, dtype=torch.float64)).Q
    S = 0.5 + 1.5 * torch.rand(D, generator=g, dtype=torch.float64)
    lam = torch.tensor([40.0, 30.0, 25.0, 20.0, 15.0, 12.0], dtype=torch.float64)
    T = S.sqrt()[:, None] * (torch.eye(D, dtype=torch.float64) + (V * (lam - 1)) @ V.T) * S.sqrt()[None, :]
    e, W = torch.linalg.eigh(T)
    return T, ((W * e.sqrt()) @ W.T).float()


def _feed(m, o, half, t0, t1):
    """Steps t0..t1 with factor gradients whose rows have second moment T on both d sides."""
    for t in range(t0, t1 + 1):
        g = torch.Generator().manual_seed(1000 + t)
        m.l1.lora_A["default"].weight.grad = torch.randn(R, D, generator=g) @ half
        m.l1.lora_B["default"].weight.grad = (torch.randn(R, D, generator=g) @ half).T.contiguous()
        o.step()


def _exact_j(o, T, side):
    X = torch.linalg.solve(o.realized_dside_metric(0, side), T)
    return (1 - X.diagonal().sum() / (T.shape[0] * (X * X.T).sum()).sqrt()).item()


def test_frame_scaled_is_window_stats_frame_and_frame_j_its_forward_estimate():
    g = torch.Generator().manual_seed(0)
    m, r, d, k = 9, 4, 24, 5
    Z = torch.randn(m, r, d, generator=g, dtype=torch.float64) * (0.5 + torch.rand(d, generator=g, dtype=torch.float64))
    om = 0.9 ** torch.arange(m - 1, -1, -1, dtype=torch.float64)
    v = 0.5 + torch.rand(d, generator=g, dtype=torch.float64)
    e = 0.01 + 0.1 * torch.rand(d, generator=g, dtype=torch.float64)
    U = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64)).Q
    ws = mc.WindowStats(Z * v, om, 0.83, e)
    ref, fr = ws.frame(U), mc.frame_scaled(Z, om, 0.83, e, U, mc.window_gram(Z, om), v)
    assert ref.keys() == fr.keys()
    for key in ref:
        torch.testing.assert_close(fr[key], ref[key], rtol=1e-10, atol=1e-12)
    w0, w = torch.tensor(0.7, dtype=torch.float64), torch.rand(k, generator=g, dtype=torch.float64) - 0.3
    assert mc.frame_j(fr, w0, w, d).item() == pytest.approx(ws.terms(w0, U, w)["J"].item(), abs=1e-12)
    # the level cone on the frame is the nested "level" family's solve
    Kk = 1.0 + 3.0 * torch.rand(k, generator=g, dtype=torch.float64)
    w0r, wr = mc.solve_atoms(ref, mc.nested_families(Kk)["level"])
    lv = LR._dgf_level(fr, Kk)
    if bool(w0r > 0) and bool(((wr + w0r) * Kk > 0).all()):
        assert lv is not None
        torch.testing.assert_close(lv[0], w0r, rtol=1e-8, atol=0)
        torch.testing.assert_close(lv[1], wr, rtol=1e-7, atol=1e-10)


def test_d1_is_the_leftover_variance_of_the_refreshed_fit():
    """R of rank l - 4 with unit diagonal: the Nyström solve is exact up to its shift (no residual fill), so d1 is the
    centred log of the replay's dense `leftover_h` (scripts/diag/dmm_residual.py:74-77) on polon's new basis; and the
    kept Nyström factor refit at m is the top-k of m^-1/2 R m^-1/2."""
    m, o = _one(True, every=10 ** 9)
    st = o._lr_store[((D, D), "A")]
    ell = o._ny_dims(st)[2]
    g = torch.Generator().manual_seed(3)
    W = torch.randn(D, ell - 4, generator=g, dtype=torch.float64) * torch.logspace(0, -0.5, ell - 4, dtype=torch.float64)
    W = W / W.norm(dim=1, keepdim=True)
    Rm = W @ W.T                                                        # rank l - 4, unit diagonal
    Om = torch.cat([o._U(st)[0], o._G(st, (0,), "A")[0]], 1).double()
    o._ny_set(st, (Rm @ Om).float().unsqueeze(0))
    raw = 0.5 + torch.rand(D, generator=g)
    o.pair_state[0]["Q"].copy_(raw)
    st["Dw"][0].copy_(raw)                                              # same coordinates before and after
    sb = o._lr_store[((D, D), "B")]                                     # the B side only has to run
    o._ny_set(sb, (Rm @ torch.cat([o._U(sb)[0], o._G(sb, (0,), "B")[0]], 1).double()).float().unsqueeze(0))
    o.pair_state[0]["P"].fill_(1.0)
    _force(o)
    U = o._U(st)[0].double()
    RU = Rm @ U
    h = Rm.diagonal() - 2.0 * (U * RU).sum(1) + ((U @ (U.T @ RU)) * U).sum(1)
    h = h.clamp_min(1e-6 * h.abs().mean())
    assert h.log().std() > 0.1
    torch.testing.assert_close(st["dgp"][0].double(), h.log() - h.log().mean(), rtol=0, atol=2e-3)
    assert bool(st["dgok"][0]) and st["dgth"][0] == 0
    assert torch.equal(st["dgm"][0], torch.ones(D)) and torch.equal(st["dgU"][0], o._U(st)[0])
    assert torch.equal(st["dgK"][0], st["K"][0])
    mv = torch.exp(0.7 * st["dgp"][0])
    Ut, Kt = LR._dgf_top(*o._dgf_refit(*(st[x][:1] for x in ("dgUf", "dgMf", "dgDw", "dgraw")), mv.unsqueeze(0), 0,
                                       "A")[:3], K)
    lam, Vv = torch.linalg.eigh(Rm / (mv.double().sqrt()[:, None] * mv.double().sqrt()[None, :]))
    torch.testing.assert_close(Kt[0].double().sort().values, lam[-K:], rtol=2e-3, atol=0)
    assert ((Vv[:, -K:].T @ Ut[0].double()) ** 2).sum().item() == pytest.approx(K, rel=2e-3)


@pytest.mark.parametrize("state,ny", [("fp32", "dense"), ("compact", "resid8")])
def test_theta_zero_is_the_level_fit_path_bitwise(state, ny):
    """With no θ fitted (the window never holds 3 DGF_MIN_UPD updates) every refresh deploys polon's own pair and
    m = 1: parameters and the shared state equal the lowrank_level_fit run bit for bit, while the rows, d1 and the
    Nyström factor are still formed."""
    kw = dict(state=state, ny=ny, lowrank_refresh_every=8)
    (m0, o0), (m1, o1) = _dg(lowrank_diag_fit=False, **kw), _dg(**kw)
    o1.DGF_MIN_UPD = 10 ** 9
    _run(m0, o0, 1, 30); _run(m1, o1, 1, 30)
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)
    t0, t1 = _state_tensors(o0), _state_tensors(o1)
    extra = {key for key in t1 if key.rsplit(".", 1)[-1].startswith(("dg", "lrdg"))}
    assert t1.keys() - extra == t0.keys() and extra
    for key in t0:
        assert torch.equal(t0[key], t1[key]), key
    for (gkey, side), st in o1._lr_store.items():
        assert bool((st["dgth"] == 0).all()) and bool((st["dgm"] == 1).all()) and bool(st["dgok"].all())
        assert torch.equal(st["dgU"], o1._U(st).float()) and torch.equal(st["dgK"], st["K"])
        assert st["dgp"].std(-1).min() > 0 and len(o1._dgf_rows[(gkey, side)]) == 6      # steps 25..30
        assert (st["lvl"] - 1).abs().max() > 1e-3
    assert not any(k.startswith("lrdg") for st in o0.pair_state.values() for k in st)
    assert not any(x in st for st in o0._lr_store.values() for x in LR.DGF_STATE + SNAP)


def test_fit_recovers_a_planted_diagonal_mismatch_and_lowers_the_exact_j(capsys):
    T, half = _planted()
    (m0, o0), (m1, o1) = _one(False), _one(True)
    _feed(m0, o0, half, 1, 90); _feed(m1, o1, half, 1, 90)
    for side in ("A", "B"):         # the first interval had no refresh behind it: nothing fitted, same metric
        assert o1._lr_store[((D, D), side)]["dgth"][0] == 0
        assert _exact_j(o1, T, side) == pytest.approx(_exact_j(o0, T, side), abs=1e-6)
    capsys.readouterr()
    _feed(m0, o0, half, 91, 270); _feed(m1, o1, half, 91, 270)
    ev = [json.loads(l) for l in capsys.readouterr().out.splitlines() if '"diag_fit"' in l]
    assert [e["step"] for e in ev] == [180, 270]
    for side in ("A", "B"):
        name = f"l1[default].{side}"
        st = o1._lr_store[((D, D), side)]
        th = st["dgth"][0].item()
        assert 0.6 < th < 1.5                                           # the planted coefficient is near +1
        assert ev[0]["accept"][name] == 1.0 and ev[0]["check"][name] > 0 and ev[0]["n_upd"][name] == 90.0
        assert ev[0]["dtheta"][name] == pytest.approx(ev[0]["theta"][name]) and ev[0]["dtheta"][name] > 0.6
        assert ev[1]["theta"][name] == pytest.approx(th) and ev[1]["theta_prev"][name] == ev[0]["theta"][name]
        torch.testing.assert_close(st["dgm"][0], torch.exp(th * st["dgp"][0]))
        assert _exact_j(o1, T, side) < _exact_j(o0, T, side) - 0.02     # 0.054 against 0.103 (A), 0.055 / 0.103 (B)
        # the deployed pair is the refit in the coordinates D0 m, not polon's own; polon's chain is untouched
        assert not torch.allclose(st["dgK"][0], st["K"][0], rtol=0.2)
        s0 = o0._lr_store[((D, D), side)]
        for x in ("K", "Dw", "U", "Ny", "nref"):
            assert torch.equal(st[x], s0[x]), x
        # the step and the analysis accessors read D0 m and the deployed pair at the fitted level
        Dm, U, Kd = o1.applied_dside_factors(0, side)
        q = o1.pair_state[0]["Q" if side == "A" else "P"].float()
        torch.testing.assert_close(Dm, (q / q.max() + 1e-4) * st["dgm"][0], rtol=1e-5, atol=0)
        torch.testing.assert_close(Kd, st["dgK"][0] / st["lvl"][0])
        assert torch.equal(U, st["dgU"][0])


def test_the_deployed_basis_always_belongs_to_the_current_diagonal(capsys):
    """After every refresh the deployed pair is the refit of that refresh's Nyström factor in the coordinates of the
    multiplier the step applies (never a basis from another diagonal), and a multiplier that moves without a refit
    stops the step. The event carries the held-out estimates at the previous θ, the chosen θ and θ = 0."""
    T, half = _planted(seed=2)
    m, o = _one(True, every=45)
    seen = 0
    for t1 in (45, 90, 135, 180):
        capsys.readouterr()
        _feed(m, o, half, t1 - 44, t1)
        ev = [json.loads(l) for l in capsys.readouterr().out.splitlines() if '"diag_fit"' in l][-1]
        assert ev["step"] == t1 and ev["fit_sec"] >= 0 and ev["rows_gb"] >= 0
        for side in ("A", "B"):
            st = o._lr_store[((D, D), side)]
            name = f"l1[default].{side}"
            th = st["dgth"][0].item()
            assert torch.equal(st["dgm"], st["dgmU"])
            torch.testing.assert_close(st["dgm"][0], torch.exp(th * st["dgp"][0]))
            if th == 0:
                assert torch.equal(st["dgU"], o._U(st)) and torch.equal(st["dgK"], st["K"])
            else:
                seen += 1
                Ut, Kt = LR._dgf_top(*o._dgf_refit(*(st[x] for x in ("dgUf", "dgMf", "dgDw", "dgraw")), st["dgm"], 0,
                                                   side)[:3], K)
                torch.testing.assert_close(st["dgK"], Kt, rtol=1e-4, atol=0)
                torch.testing.assert_close(st["dgU"] @ st["dgU"].mT @ Ut, Ut, rtol=0, atol=1e-3)     # the same span
            if ev["fitted"][name]:
                jp, jn = ev["Jhat_prev"][name], ev["Jhat_new"][name]
                assert (jn < jp) if ev["accept"][name] else (jn == jp)
                if ev["accept"][name]:
                    assert ev["check"][name] == pytest.approx(jp - jn, abs=1e-6)
                if ev["theta_prev"][name] == 0:
                    assert ev["Jhat_zero"][name] == jp
    assert seen >= 4
    st = o._lr_store[((D, D), "A")]
    st["dgm"].mul_(1.5)                                                 # a diagonal moved without re-extraction
    o._lr_cache = {}
    with pytest.raises(RuntimeError, match="multiplier moved without a refit"):
        _feed(m, o, half, 181, 181)


def test_fit_is_deterministic():
    T, half = _planted(seed=1)
    runs = []
    for _ in range(2):
        m, o = _one(True, every=45)
        _feed(m, o, half, 1, 135)
        runs.append((m, o))
    (ma, oa), (mb, ob) = runs
    assert any(bool((st["dgth"] != 0).any()) for st in oa._lr_store.values())
    for a, b in zip(ma.parameters(), mb.parameters()):
        assert torch.equal(a, b)
    ta, tb = _state_tensors(oa), _state_tensors(ob)
    assert ta.keys() == tb.keys()
    for key in ta:
        assert torch.equal(ta[key], tb[key]), key


def test_state_shapes_dtypes_and_views():
    m, o = _dg(state="compact", ny="resid8", lowrank_refresh_every=8)
    _run(m, o, 1, 9)
    for idxs, gkey, side, dkey, st, j, i in _members(o):
        n, d, k = len(idxs), st["Dw"].shape[1], st["K"].shape[1]
        ell = o._ny_dims(st)[2]
        shapes = {"dgth": (n,), "dgm": (n, d), "dgU": (n, d, k), "dgK": (n, k), "dgp": (n, d), "dgok": (n,),
                  "dgUf": (n, d, ell), "dgMf": (n, ell, ell), "dgDw": (n, d), "dgraw": (n, d), "dgmU": (n, d)}
        for x, shape in shapes.items():
            assert tuple(st[x].shape) == shape, x
            assert st[x].dtype == (torch.bool if x == "dgok" else torch.float32), x
        for x in LR.DGF_STATE:      # pair_state holds views of the store rows (checkpointed in place)
            assert o.pair_state[i][f"lrdg{x[2:]}_{side}"].data_ptr() == st[x][j].data_ptr()
        assert not any(f"lr{x}_{side}" in o.pair_state[i] for x in SNAP)
        rows = o._dgf_rows[(gkey, side)]
        assert len(rows) == 1 and rows[0].dtype == torch.float32 and rows[0].shape[0] == n and rows[0].shape[2] == d


def test_diag_fit_checkpoint_round_trip(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper
    kw = dict(state="compact", ny="resid8", lowrank_refresh_every=6)
    src_model = _PeftLikeWrapper(Tiny())
    _, src = _dg(model=src_model.inner, **kw)
    for st in src._lr_store.values():       # a fitted θ on every side: the refreshes below deploy its refit
        st["dgth"].copy_(torch.linspace(-0.8, 0.9, st["dgth"].numel()))
    _run(src_model.inner, src, 1, 15)
    for st in src._lr_store.values():
        assert (st["dgm"] - 1).abs().max() > 0.05 and not torch.allclose(st["dgU"], src._U(st).float(), atol=1e-2)
    ckpt = ckpt_dir_for_step(tmp_path / "dg", step=15)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=15, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    dst_model = _PeftLikeWrapper(Tiny())
    _, dst = _dg(model=dst_model.inner, **kw)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    _equal_state(src, dst)
    for key, st in dst._lr_store.items():
        for x in LR.DGF_STATE:
            assert torch.equal(st[x], src._lr_store[key][x]), x
        assert not bool(st["dgok"].any())           # the open interval is dropped by a load
    assert dst._dgf_rows == {}
    _run(dst_model.inner, dst, 16, 17); _run(src_model.inner, src, 16, 17)
    for a, b in zip(src_model.inner.parameters(), dst_model.inner.parameters()):
        assert torch.equal(a, b)                    # θ, m and the deployed pair were restored: the same steps
    _run(dst_model.inner, dst, 18, 30)              # through refreshes: the interval reopens at the first one
    assert all(bool(torch.isfinite(p).all()) for p in dst_model.inner.parameters())
    assert all(bool(st["dgok"].all()) for st in dst._lr_store.values())
    off_model = _PeftLikeWrapper(Tiny())
    _, off = _dg(model=off_model.inner, lowrank_diag_fit=False, **kw)
    with pytest.raises(ValueError, match="lowrank_diag_fit"):
        load_checkpoint(ckpt, bare_model=off_model, optimizer=off, scheduler=None)
    # a flag-off checkpoint resumes a flag-on run at θ = 0 with polon's own pair deployed
    plain_model = _PeftLikeWrapper(Tiny())
    _, plain = _dg(model=plain_model.inner, lowrank_diag_fit=False, **kw)
    _run(plain_model.inner, plain, 1, 15)
    ckpt0 = ckpt_dir_for_step(tmp_path / "plain", step=15)
    save_checkpoint(ckpt0, bare_model=plain_model, optimizer=plain, scheduler=None, step=15, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    on_model = _PeftLikeWrapper(Tiny())
    _, on = _dg(model=on_model.inner, **kw)
    on.DGF_MIN_UPD = 10 ** 9
    load_checkpoint(ckpt0, bare_model=on_model, optimizer=on, scheduler=None)
    for st in on._lr_store.values():
        assert bool((st["dgth"] == 0).all()) and torch.equal(st["dgU"], on._U(st).float())
        assert torch.equal(st["dgK"], st["K"]) and bool((st["K"] != 1).any())
    lv_model = _PeftLikeWrapper(Tiny())             # the same load without the flag: the same steps while θ = 0
    _, lv = _dg(model=lv_model.inner, lowrank_diag_fit=False, **kw)
    load_checkpoint(ckpt0, bare_model=lv_model, optimizer=lv, scheduler=None)
    _run(on_model.inner, on, 16, 26); _run(lv_model.inner, lv, 16, 26)
    for a, b in zip(on_model.inner.parameters(), lv_model.inner.parameters()):
        assert torch.equal(a, b)


@pytest.mark.parametrize("kw,match", [
    (dict(lowrank_level_fit=False), "lowrank_diag_fit requires.*lowrank_level_fit"),
    (dict(lowrank_select="kl"), "lowrank_diag_fit requires.*lowrank_select='top'"),
    (dict(lowrank_level_rule="ls"), "lowrank_diag_fit requires.*lowrank_level_rule='r1p'"),
    (dict(lowrank_stagger=2), "lowrank_diag_fit requires.*lowrank_stagger=1"),
    (dict(lowrank_core_only=True), "lowrank_diag_fit requires.*lowrank_core_only off"),
    (dict(lowrank_diag_mm=True), "lowrank_level_fit requires.*lowrank_diag_mm off"),
])
def test_diag_fit_refuses_unsupported_configurations(kw, match):
    with pytest.raises(ValueError, match=match):
        _dg(**kw)


def test_diag_fit_is_eager_only_and_its_cli_flag_round_trips():
    from lora_playground.optim import build_optimizer
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    m, o = _dg()
    with pytest.raises(ValueError, match="lowrank_diag_fit is eager-only"):
        o.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    P = make_parser()
    assert P.parse_args([]).lowrank_diag_fit is False
    assert P.parse_args(["--lowrank_diag_fit"]).lowrank_diag_fit is True
    assert P.parse_args(["--lowrank_diag_fit", "--no-lowrank_diag_fit"]).lowrank_diag_fit is False
    assert "lowrank_diag_fit" in CONFIG_FIELDS

    def build(**kw):
        torch.manual_seed(0)
        return build_optimizer(Tiny(), optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", lowrank_rank=6, lowrank_oversample=8,
                               lowrank_probe="rademacher", polar_method="polar_express", muon_ns_steps=8,
                               cw_merged_fro=True, lowrank_level_fit=True, lowrank_select="top", **kw)
    assert build().lowrank_diag_fit is False and build(lowrank_diag_fit=False).lowrank_diag_fit is False
    assert build(lowrank_diag_fit=True).lowrank_diag_fit is True
