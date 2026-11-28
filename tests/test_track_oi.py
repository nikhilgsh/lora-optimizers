"""lowrank_track="oi": the linear criterion's per-update rule on the d side of LowRankCurvatureWhitenLoRA (variant
"adfd_noD" of the linear-criterion study's scripts/diag/online_linear.py `adf_step`): one orthogonal-iteration step of
U, running-average K at the pre-block basis, trace-conserving level. CPU, tiny tensors; float64 only as reference."""
import pytest
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_dense_ref import _members, _opt, _run
from tests.test_lowrank_refresh_cholqr import PROD, Lora, Tiny
from tests.test_lowrank_sketch_stride import _state_tensors

D, R, K = 64, 16, 6
CB = PROD["curvature_beta"]


def _oi(**kw):
    return _opt(dense=False, **{**dict(cw_merged_fro=True, lowrank_track="oi", lowrank_refresh_warmup=True,
                                       lowrank_refresh_every=1000), **kw})


class _One(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = Lora(D, D, R)


def _one(track="oi", **kw):
    torch.manual_seed(0)
    m = _One()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    return m, LR(m, lr=1e-3, **PROD, lowrank_rank=K, lowrank_oversample=8, lowrank_probe="rademacher",
                 precond="one-sided", lowrank_refresh_every=1000, lowrank_refresh_warmup=True, lowrank_state="fp32",
                 cw_merged_fro=True, lowrank_track=track, **kw)


def _spiked(seed=0):
    """T = S^1/2 (c I + V Λ Vᵀ) S^1/2: six directions well above a flat complement."""
    g = torch.Generator().manual_seed(seed)
    V = torch.linalg.qr(torch.randn(D, K, generator=g, dtype=torch.float64)).Q
    S = 0.5 + 1.5 * torch.rand(D, generator=g, dtype=torch.float64)
    lam = torch.tensor([60.0, 45.0, 34.0, 26.0, 20.0, 15.0], dtype=torch.float64)
    T = S.sqrt()[:, None] * (torch.eye(D, dtype=torch.float64) + (V * lam) @ V.T) * S.sqrt()[None, :]
    e, W = torch.linalg.eigh(T)
    return T, ((W * e.sqrt()) @ W.T).float()


def _feed(m, o, half, t0, t1):
    for t in range(t0, t1 + 1):
        g = torch.Generator().manual_seed(1000 + t)
        m.l1.lora_A["default"].weight.grad = torch.randn(R, D, generator=g) @ half
        m.l1.lora_B["default"].weight.grad = (torch.randn(R, D, generator=g) @ half).T.contiguous()
        o.step()


def _ref_step(U, Kd, ell, Zt, beta):
    """`adf_step` with blocks "UKld", order "jacobi", U step "orth" (online_linear.py:64-119), in float64, for one
    whitened block Zt (r x d): returns (U, K, ℓ)."""
    d, k = U.shape
    rho = 1.0 - beta
    V = Zt @ U
    tr_model = (d - k) * ell + Kd.sum()
    Q, Rq = torch.linalg.qr(U * Kd + (rho / beta) * (Zt.T @ V))
    Un = Q * torch.sign(Rq.diagonal()).unsqueeze(0)
    Kn = beta * Kd + rho * V.square().sum(0)
    return Un, Kn, (beta * tr_model + rho * Zt.square().sum() - Kn.sum()) / (d - k)


def test_one_update_is_the_replays_adf_step():
    m, o = _one()
    T, half = _spiked()
    _feed(m, o, half, 1, 64)                                            # polon through its refresh at step 64
    st = o._lr_store[((D, D), "A")]
    assert bool((st["oion"] == 1).all()) and bool((st["oil"] == 1).all())
    assert torch.equal(st["oiU"], o._U(st)) and torch.equal(st["oiK"], st["K"])       # the initial state: polon's pair
    U0, K0, l0 = st["oiU"][0].double().clone(), st["oiK"][0].double().clone(), st["oil"][0].double().clone()
    ny0 = o._ny_get(st).clone()
    q = o.pair_state[0]["Q"].double().clone()                           # the diagonal before the block (64 updates)
    g = torch.Generator().manual_seed(1065)
    gA = torch.randn(R, D, generator=g) @ half
    _feed(m, o, half, 65, 65)
    Zt = (gA.double() / R ** 0.5) * ((q / q.max() + 1e-4).rsqrt() * ((1 - CB ** 64) / q.max()).sqrt())
    Un, Kn, ln = _ref_step(U0, K0, l0, Zt, CB)
    torch.testing.assert_close(st["oiK"][0].double(), Kn, rtol=1e-5, atol=0)
    assert st["oil"][0].item() == pytest.approx(ln.item(), rel=1e-5)
    torch.testing.assert_close(st["oiU"][0].double(), Un, rtol=0, atol=2e-6)
    assert torch.equal(o._ny_get(st), ny0)                              # no sketch update once tracking
    grp = o._lowrank_group([0])
    torch.testing.assert_close(grp["A"][1][0], st["oiK"][0] / st["oil"][0] - 1.0)      # the step reads K / ℓ
    assert torch.equal(grp["A"][0], st["oiU"])
    o._lr_cache = {}
    Dm, U, Kd = o.applied_dside_factors(0, "A")
    torch.testing.assert_close(Kd, st["oiK"][0] / st["oil"][0])


def test_stationary_stream_converges_to_the_top_k_of_the_whitened_second_moment():
    """Top-k eigenvectors / eigenvalues of C = D0^-1/2 T D0^-1/2 (unit diagonal), the level to the mean of the
    complement's eigenvalues; U stays orthonormal; no refresh after the hand-over."""
    T, half = _spiked()
    m, o = _one()
    _feed(m, o, half, 1, 700)
    dg = T.diagonal()
    Dp = dg / dg.max() + 1e-4
    C = (T / dg.max()) / (Dp.sqrt()[:, None] * Dp.sqrt()[None, :])
    lam, V = torch.linalg.eigh(C)
    for side in ("A", "B"):
        st = o._lr_store[((D, D), side)]
        U = st["oiU"][0].double()
        assert int(st["nref"][0]) == 7                                  # steps 1, 2, ..., 64 only
        assert (U.T @ U - torch.eye(K, dtype=torch.float64)).abs().max() < 1e-5
        assert ((V[:, -K:].T @ U) ** 2).sum().item() / K > 0.985        # the same subspace
        torch.testing.assert_close(st["oiK"][0].double().sort().values, lam[-K:], rtol=0.15, atol=0)
        assert st["oil"][0].item() == pytest.approx(lam[:-K].mean().item(), rel=0.05)
        # the fixed points of the rule's own statistics: K_i = u_iᵀ C u_i, ℓ = tr(P C) / (d - k) at its basis
        Kq = ((C @ U) * U).sum(0)
        torch.testing.assert_close(st["oiK"][0].double(), Kq, rtol=0.15, atol=0)
        assert st["oil"][0].item() == pytest.approx(((C.diagonal().sum() - Kq.sum()) / (D - K)).item(), rel=0.05)


def test_before_the_hand_over_the_run_is_polon_bitwise_and_flag_off_carries_no_state():
    T, half = _spiked(seed=1)
    (m0, o0), (m1, o1) = _one(track="off"), _one()
    _feed(m0, o0, half, 1, 64); _feed(m1, o1, half, 1, 64)
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)
    t0, t1 = _state_tensors(o0), _state_tensors(o1)
    extra = {key for key in t1 if key.rsplit(".", 1)[-1].startswith(("oi", "lroi"))}
    assert t1.keys() - extra == t0.keys() and extra
    for key in t0:
        assert torch.equal(t0[key], t1[key]), key
    assert not any(k.startswith("lroi") for st in o0.pair_state.values() for k in st)
    _feed(m0, o0, half, 65, 80); _feed(m1, o1, half, 65, 80)
    assert any(not torch.equal(a, b) for a, b in zip(m0.parameters(), m1.parameters()))
    assert all(bool(torch.isfinite(p).all()) for p in m1.parameters())


def test_track_is_deterministic_with_expected_shapes_dtypes_and_views():
    runs = []
    for _ in range(2):
        m, o = _oi(state="compact", ny="resid8", lowrank_sketch_stride=1)
        _run(m, o, 1, 90)
        runs.append((m, o))
    (ma, oa), (mb, ob) = runs
    for a, b in zip(ma.parameters(), mb.parameters()):
        assert torch.equal(a, b)
    ta, tb = _state_tensors(oa), _state_tensors(ob)
    assert ta.keys() == tb.keys()
    for key in ta:
        assert torch.equal(ta[key], tb[key]), key
    for idxs, gkey, side, dkey, st, j, i in _members(oa):
        n, d, k = len(idxs), st["Dw"].shape[1], st["K"].shape[1]
        for x, shape in {"oiU": (n, d, k), "oiK": (n, k), "oil": (n,), "oion": (n,)}.items():
            assert tuple(st[x].shape) == shape and st[x].dtype == torch.float32, x
            assert oa.pair_state[i][f"lr{x}_{side}"].data_ptr() == st[x][j].data_ptr()
        assert bool((st["oion"] == 1).all()) and bool((st["oil"] > 0).all()) and bool((st["oiK"] > 0).all())
        assert not torch.equal(st["oiU"], oa._U(st))                    # 13 updates after the hand-over
        eye = torch.eye(k)
        assert (st["oiU"].mT @ st["oiU"] - eye).abs().max() < 1e-5


def test_track_checkpoint_round_trip(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper
    kw = dict(state="compact", ny="resid8")
    src_model = _PeftLikeWrapper(Tiny())
    _, src = _oi(model=src_model.inner, **kw)
    _run(src_model.inner, src, 1, 75)
    ckpt = ckpt_dir_for_step(tmp_path / "oi", step=75)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=75, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    dst_model = _PeftLikeWrapper(Tiny())
    _, dst = _oi(model=dst_model.inner, **kw)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    _equal_state(src, dst)
    for key, st in dst._lr_store.items():
        assert bool((st["oion"] == 1).all())
        for x in LR.OI_STATE:
            assert torch.equal(st[x], src._lr_store[key][x]), x
    _run(dst_model.inner, dst, 76, 140); _run(src_model.inner, src, 76, 140)
    for a, b in zip(src_model.inner.parameters(), dst_model.inner.parameters()):
        assert torch.equal(a, b)
    off_model = _PeftLikeWrapper(Tiny())
    _, off = _oi(model=off_model.inner, lowrank_track="off", **kw)
    with pytest.raises(ValueError, match="lowrank_track='oi'"):
        load_checkpoint(ckpt, bare_model=off_model, optimizer=off, scheduler=None)
    # a flag-off checkpoint from before the hand-over resumes a flag-on run on polon's pair
    plain_model = _PeftLikeWrapper(Tiny())
    _, plain = _oi(model=plain_model.inner, lowrank_track="off", **kw)
    _run(plain_model.inner, plain, 1, 40)
    ckpt0 = ckpt_dir_for_step(tmp_path / "plain", step=40)
    save_checkpoint(ckpt0, bare_model=plain_model, optimizer=plain, scheduler=None, step=40, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    on_model = _PeftLikeWrapper(Tiny())
    _, on = _oi(model=on_model.inner, **kw)
    load_checkpoint(ckpt0, bare_model=on_model, optimizer=on, scheduler=None)
    for st in on._lr_store.values():
        assert bool((st["oion"] == 0).all()) and torch.equal(st["oiU"], on._U(st).float())
        assert torch.equal(st["oiK"], st["K"])
    _run(on_model.inner, on, 41, 63); _run(plain_model.inner, plain, 41, 63)
    for a, b in zip(on_model.inner.parameters(), plain_model.inner.parameters()):
        assert torch.equal(a, b)


@pytest.mark.parametrize("kw,match", [
    (dict(lowrank_track="pow"), "lowrank_track must be"),
    (dict(lowrank_level_fit=True), "lowrank_track='oi' requires.*lowrank_level_fit"),
    (dict(precond="product"), "lowrank_track='oi' requires.*precond='one-sided'"),
    (dict(cw_merged_fro=False), "lowrank_track='oi' requires.*cw_merged_fro"),
    (dict(lowrank_stagger=2), "lowrank_track='oi' requires.*lowrank_stagger=1"),
])
def test_track_refuses_unsupported_configurations(kw, match):
    with pytest.raises(ValueError, match=match):
        _oi(**kw)


def test_track_is_eager_only_and_its_cli_flag_round_trips():
    from lora_playground.optim import build_optimizer
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    m, o = _oi()
    with pytest.raises(ValueError, match="lowrank_track='oi' is eager-only"):
        o.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    P = make_parser()
    assert P.parse_args([]).lowrank_track == "off"
    assert P.parse_args(["--lowrank_track", "oi"]).lowrank_track == "oi"
    assert "lowrank_track" in CONFIG_FIELDS

    def build(**kw):
        torch.manual_seed(0)
        return build_optimizer(Tiny(), optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", lowrank_rank=6, lowrank_oversample=8,
                               lowrank_probe="rademacher", polar_method="polar_express", muon_ns_steps=8,
                               cw_merged_fro=True, **kw)
    assert build().lowrank_track == "off" and build(lowrank_track="oi").lowrank_track == "oi"
