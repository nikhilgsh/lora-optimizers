"""lowrank_dense_ref: the dense d-side metric of LowRankCurvatureWhitenLoRA (diagnostic reference).

Q̂_dense = D_t^1/2 C D_t^1/2,  C = D_r^-1/2 (Td / τ + δ I) D_r^-1/2,  τ = max diag Td,  D_r = diag(Td) / τ + δ,
D_t = q / max q + δ (polon's live damped diagonal); the step applies D_t^-1/2 (I + Th), I + Th = C^-1/2.
CPU, tiny tensors; float64 only as the reference."""
import pytest
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from lora_playground.warm_sketch import refresh
from tests.test_lowrank_refresh_cholqr import PROD, Tiny

DELTA = PROD["delta"]


def _opt(dense=True, state="fp32", ny="dense", model=None, **kw):
    torch.manual_seed(0)
    m = Tiny() if model is None else model
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    kw = {**dict(lowrank_probe="rademacher", precond="one-sided", lowrank_refresh_every=10 ** 9), **kw}
    if dense:
        kw["lowrank_dense_ref"] = True
    return m, LR(m, lr=1e-2, **PROD, lowrank_rank=6, lowrank_oversample=8, lowrank_state=state, lowrank_ny_store=ny,
                 **kw)


def _grads(m, t):
    g = torch.Generator().manual_seed(1000 + t)
    for p in m.parameters():
        p.grad = torch.randn(p.shape, generator=g) * (1 + torch.arange(p.shape[-1]) % 5)


def _run(m, o, t0, t1, grads=_grads):
    for t in range(t0, t1 + 1):
        grads(m, t)
        o.step()


def _force(o):
    o._lr_cache = {}
    o._lowrank_refresh(force=True)


def _members(o):
    for idxs, gkey in o._lr_groups.items():
        for side, dkey in (("A", "Q"), ("B", "P")):
            s = o._lr_store[(gkey, side)]
            for j, i in enumerate(idxs):
                yield idxs, gkey, side, dkey, s, j, i


def _rhat(U, K):
    return torch.eye(U.shape[0], dtype=U.dtype) + (U * (K - 1)) @ U.T


def _hadamard(d):
    H = torch.ones(1, 1, dtype=torch.float64)
    while H.shape[0] < d:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / d ** 0.5


def _dense_metric_ref(Td, q, delta):
    """float64 reference of D_t^1/2 C D_t^1/2."""
    tau = Td.diagonal().max()
    Dr = Td.diagonal() / tau + delta
    C = (Td / tau + delta * torch.eye(Td.shape[0], dtype=Td.dtype)) / (Dr.sqrt()[:, None] * Dr.sqrt()[None, :])
    Dt = q / q.max() + delta
    return Dt.sqrt()[:, None] * C * Dt.sqrt()[None, :]


def _rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def test_dense_operator_matches_polon_on_an_exact_low_rank_plus_diagonal_metric():
    """T = Dg^1/2 (I + U(K - I)Uᵀ) Dg^1/2 with unit-diagonal R (Hadamard columns, Σ(K - 1) = 0). polon's refresh with
    a full probe and k = d - 2 recovers R exactly, so its metric is D^1/2 R D^1/2, D = Dg / max Dg + δ; the dense
    metric is T / τ + δ I. They differ by δ (I - R)-sized terms only."""
    m, o = _opt()
    d, kt = 64, 4
    U0 = _hadamard(d)[:, 1:1 + kt]
    K0 = torch.tensor([3.0, 0.5, 0.3, 0.2], dtype=torch.float64)            # Σ (K - 1) = 0: diag R = 1
    R = _rhat(U0, K0)
    torch.testing.assert_close(R.diagonal(), torch.ones(d, dtype=torch.float64))
    Dg = 0.3 + 0.7 * torch.rand(d, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    T = Dg.sqrt()[:, None] * R * Dg.sqrt()[None, :]
    # polon: the reference refresh (lora_playground.warm_sketch.refresh mirrors _refresh_fit / _refresh_write) in the
    # coordinates whitened by raw = diag T, many probes (l = d), k = d - 2
    Om = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(1), dtype=torch.float64)).Q
    Uk, Kk = refresh(R @ Om, Om, Dg, Dg, d - 2)
    D = Dg / Dg.max() + DELTA
    polon = D.sqrt()[:, None] * _rhat(Uk, Kk) * D.sqrt()[None, :]
    assert _rel(_rhat(Uk, Kk), R) < 1e-5
    n = 0
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        if s["Td"].shape[-1] != d:
            continue
        o.pair_state[i][dkey].copy_(Dg)                                       # q = diag T: D_t = D_r
        s["Td"][j].copy_(T)
        o._dense_refresh(s, [j])
        dense = o.realized_dside_metric(i, side)
        assert _rel(dense, T / Dg.max() + DELTA * torch.eye(d, dtype=torch.float64)) < 2e-5     # the stated formula
        assert _rel(dense, polon) < 5e-4                                                         # O(δ) apart
        # the operator the step applies: S = D_t^-1/2 (I + Th), S Sᵀ = Q̂^-1
        lr = o._lowrank_group(list(idxs))
        Dih = o._rdinv_side(list(idxs), side, torch.stack([o.pair_state[x][dkey].float() for x in idxs]))[j]
        eye = torch.eye(d).unsqueeze(0).expand(len(idxs), d, d)
        S = (LR._lowrank_isqrt(lr, "A", eye * Dih.unsqueeze(0).unsqueeze(-1)) if side == "A"
             else LR._lowrank_isqrt(lr, "B", eye * Dih.unsqueeze(0).unsqueeze(-1)).transpose(-2, -1))[j].double()
        o._lr_cache = {}
        assert _rel(S @ S.T, torch.linalg.inv(polon)) < 2e-3
        n += 1
    assert n >= 2


def test_dense_operator_is_exactly_the_diagonal_one_when_td_is_diagonal():
    """Td diagonal => C = I and Th = 0 exactly: the applied operator is polon's D^-1/2 = (q / max q + δ)^-1/2, and a
    dense run whose Th is 0 (no refresh yet) steps bit for bit as the flag-off run with K = 1."""
    m, o = _opt()
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        d = s["Td"].shape[-1]
        x = 0.01 + torch.rand(d, generator=torch.Generator().manual_seed(j))
        s["Td"][j].copy_(torch.diag(x))
        s["Th"][j].fill_(0.37)
        o._dense_refresh(s, [j])
        assert torch.equal(s["Th"][j], torch.zeros(d, d))
        z = torch.randn(len(idxs), 6, d) if side == "A" else torch.randn(len(idxs), d, 6)
        out = LR._lowrank_isqrt(o._lowrank_group(list(idxs)), side, z)
        o._lr_cache = {}
        assert torch.equal(out[j], z[j])
        # the diagonal the step multiplies by is `_rdinv`'s, and at lowrank_dense_damping its δ
        q = torch.stack([o.pair_state[x][dkey].float() for x in idxs]) + x
        assert torch.equal(o._rdinv_side(list(idxs), side, q), o._rdinv(q))
    m2, o2 = _opt(lowrank_dense_damping=0.05)
    q = 0.01 + torch.rand(3, 64)
    torch.testing.assert_close(o2._rdinv_side([0, 2], "A", q), (q / q.amax(-1, keepdim=True) + 0.05).rsqrt(),
                               rtol=1e-6, atol=0)
    assert not torch.allclose(o2._rdinv_side([0, 2], "A", q), o2._rdinv(q))
    # end to end, Th = 0 (no refresh): the dense run is the flag-off run
    (ma, oa), (mb, ob) = _opt(dense=True), _opt(dense=False)
    _run(ma, oa, 1, 8); _run(mb, ob, 1, 8)
    for a, b in zip(ma.parameters(), mb.parameters()):
        assert torch.equal(a, b)
    assert all(bool((s["tdok"] == 1).all()) and bool((s["Th"] == 0).all()) for s in oa._lr_store.values())


@pytest.mark.parametrize("stride", [1, 2])
def test_dense_ema_is_the_sketch_rows_at_the_sketch_decay_and_the_step_reads_the_refresh(stride):
    m, o = _opt(lowrank_sketch_stride=stride)
    cb = o.curvature_beta ** stride
    X = {(gkey, side, j): torch.zeros(s["Td"].shape[-1], s["Td"].shape[-1], dtype=torch.float64)
         for idxs, gkey, side, dkey, s, j, i in _members(o)}
    for t in range(1, 11):
        _grads(m, t)
        if t % stride == 0:
            for idxs, gkey, side, dkey, s, j, i in _members(o):
                A, B = o.pairs[i]
                Z = (A.grad if side == "A" else B.grad.T).double() / A.shape[0] ** 0.5
                X[(gkey, side, j)] = cb * X[(gkey, side, j)] + (1 - cb) * Z.T @ Z
        o.step()
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        torch.testing.assert_close(s["Td"][j].double(), X[(gkey, side, j)], rtol=1e-4, atol=1e-6)
        assert o.pair_state[i][f"lrTd_{side}"].data_ptr() == s["Td"][j].data_ptr()      # pair_state holds the view
    # the refresh (same members as the rank-k part's) writes Th from Td, and the realized metric is the formula's
    _force(o)
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        assert int(s["nref"][j]) == 1 and s["Th"][j].abs().max() > 1e-3
        ref = _dense_metric_ref(s["Td"][j].double(), o.pair_state[i][dkey].double(), DELTA)
        assert _rel(o.realized_dside_metric(i, side), ref) < 5e-3     # rank-deficient Td: 1 / δ conditioning in fp32
        with pytest.raises(NotImplementedError, match="realized_dside_metric"):
            o.applied_dside_factors(i, side)
    # the step reads Th: against a flag-off run on the same stream the next update differs
    m2, o2 = _opt(dense=False, lowrank_sketch_stride=stride)
    _run(m2, o2, 1, 10); _force(o2)
    _run(m, o, 11, 11); _run(m2, o2, 11, 11)
    assert all(bool(torch.isfinite(p).all()) for p in m.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(m.parameters(), m2.parameters()))


def test_dense_refresh_follows_the_rank_k_cadence():
    m, o = _opt(lowrank_refresh_every=4)
    _run(m, o, 1, 3)
    assert all(bool((s["Th"] == 0).all()) for s in o._lr_store.values())
    _run(m, o, 4, 4)
    th4 = {key: s["Th"].clone() for key, s in o._lr_store.items()}
    assert all(v.abs().max() > 1e-3 for v in th4.values())
    _run(m, o, 5, 7)
    assert all(torch.equal(s["Th"], th4[key]) for key, s in o._lr_store.items())      # frozen between refreshes
    _run(m, o, 8, 8)
    assert all(not torch.equal(s["Th"], th4[key]) for key, s in o._lr_store.items())


def _stream(d_cov):
    """Stationary rows: every factor-gradient row is N(0, Σ_side), Σ = Dg^1/2 (I + U0(K0 - I)U0ᵀ) Dg^1/2 per width."""
    def grads(m, t):
        g = torch.Generator().manual_seed(5000 + t)
        for name, p in m.named_parameters():
            if "lora_A" in name:                                  # (r, d_in): rows on the A side
                p.grad = torch.randn(p.shape, generator=g) @ d_cov[p.shape[1]]
            else:                                                 # (d_out, r): columns are the B-side rows
                p.grad = (torch.randn(p.shape[1], p.shape[0], generator=g) @ d_cov[p.shape[0]]).T
    return grads


def test_dense_seed_from_a_polon_checkpoint_has_the_level_of_a_from_scratch_dense_ema(tmp_path):
    """The branch experiment: a flag-off (polon) checkpoint resumed with lowrank_dense_ref. The seed
    Td_0 = Dw^1/2 (R̂ - Diag(diag R̂) + I) Dw^1/2 is in the EMA's units: on a stationary stream its diagonal level and
    its top eigenvalue agree with a dense EMA run from step 1 on the same stream, within sampling error (polon's
    own Dw^1/2 R̂ Dw^1/2 does not: its diagonal is ~1.4x the EMA's here). The load also refreshes Th, so the first
    step already applies the dense operator."""
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper
    sig, sqrt_cov = {}, {}
    for d in (64, 48):
        g = torch.Generator().manual_seed(d)
        U0 = torch.linalg.qr(torch.randn(d, 3, generator=g, dtype=torch.float64)).Q
        K0 = torch.tensor([30.0, 15.0, 8.0], dtype=torch.float64)
        Dg = 0.5 + torch.rand(d, generator=g, dtype=torch.float64)
        sig[d] = Dg.sqrt()[:, None] * _rhat(U0, K0) * Dg.sqrt()[None, :]
        sqrt_cov[d] = (_rhat(U0, K0.sqrt()) * Dg.sqrt()[None, :]).float()        # rows x @ this have covariance Σ
    grads = _stream(sqrt_cov)
    kw = dict(state="compact", ny="resid8", lowrank_sketch_stride=2, lowrank_refresh_every=100)
    T_END = 300

    src_model = _PeftLikeWrapper(Tiny())
    _, src = _opt(dense=False, model=src_model.inner, **kw)
    _run(src_model.inner, src, 1, T_END, grads)
    ckpt = ckpt_dir_for_step(tmp_path / "off", step=T_END)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=T_END, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})

    ref_model, ref = _opt(dense=True, **kw)                       # dense from step 1, same stream
    _run(ref_model, ref, 1, T_END, grads)

    dst_model = _PeftLikeWrapper(Tiny())
    _, dst = _opt(dense=True, model=dst_model.inner, **kw)
    assert all(bool((s["tdok"] == 0).all()) for s in dst._lr_store.values())
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    n, before = 0, {}
    for idxs, gkey, side, dkey, s, j, i in _members(dst):
        assert int(s["nref"][j]) == 3 and int(s["tdok"][j]) == 1
        ss = src._lr_store[(gkey, side)]
        Dw, U, K = ss["Dw"][j].double(), src._U(ss)[j].double(), ss["K"][j].double()
        Tp = Dw.sqrt()[:, None] * _rhat(U, K) * Dw.sqrt()[None, :]                      # polon's metric, EMA units
        T0 = Tp - torch.diag(Tp.diagonal()) + torch.diag(Dw)
        torch.testing.assert_close(s["Td"][j].double(), T0, rtol=1e-4, atol=1e-6)        # the seed's formula
        Tref = ref._lr_store[(gkey, side)]["Td"][j].double()
        d = T0.shape[0]
        # level: mean diagonal within 5% (EMA of ~6 x 100 effective rows per entry, averaged over d entries), each
        # entry within the per-entry sampling error, and both at the stream's Σ
        assert abs(T0.diagonal().mean() / Tref.diagonal().mean() - 1) < 0.05
        ratio = T0.diagonal() / Tref.diagonal()
        assert 0.6 < ratio.min() and ratio.max() < 1.6
        assert abs(Tref.diagonal().mean() / sig[d].diagonal().mean() - 1) < 0.1
        assert abs(torch.linalg.eigvalsh(T0)[-1] / torch.linalg.eigvalsh(Tref)[-1] - 1) < 0.15
        # Th was refreshed from the seed at the load: the realized metric is the formula's on Td_0 ...
        seeded = dst.realized_dside_metric(i, side)
        assert _rel(seeded, _dense_metric_ref(T0, dst.pair_state[i][dkey].double(), DELTA)) < 5e-3
        # ... while polon's own diagonal + rank-k metric sits above the EMA's level (the reason for the seed's form)
        assert Tp.diagonal().mean() / Tref.diagonal().mean() > 1.2
        before[(gkey, side)] = max(before.get((gkey, side), 0.0), _rel(s["Td"][j].double(), Tref))
        n += 1
    assert n >= 6
    # the run continues finite, and the seed washes out: 50 sketch updates at decay 0.99² leave 0.36 of it
    _run(dst_model.inner, dst, T_END + 1, T_END + 100, grads); _run(ref_model, ref, T_END + 1, T_END + 100, grads)
    assert all(bool(torch.isfinite(p).all()) for p in dst_model.inner.parameters())
    for key, s in dst._lr_store.items():
        Tref = ref._lr_store[key]["Td"]
        after = max(_rel(s["Td"][j], Tref[j]) for j in range(Tref.shape[0]))
        assert after < 0.5 * before[key]

    # a flag-on checkpoint round-trips (no re-seed: tdok = 1) and a flag-off run refuses it
    ckpt_on = ckpt_dir_for_step(tmp_path / "on", step=T_END + 100)
    save_checkpoint(ckpt_on, bare_model=dst_model, optimizer=dst, scheduler=None, step=T_END + 100, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    re_model = _PeftLikeWrapper(Tiny())
    _, re = _opt(dense=True, model=re_model.inner, **kw)
    load_checkpoint(ckpt_on, bare_model=re_model, optimizer=re, scheduler=None)
    _equal_state(dst, re)
    _run(dst_model.inner, dst, T_END + 101, T_END + 104, grads); _run(re_model.inner, re, T_END + 101, T_END + 104, grads)
    _equal_state(dst, re)
    off_model = _PeftLikeWrapper(Tiny())
    _, off = _opt(dense=False, model=off_model.inner, **kw)
    with pytest.raises(ValueError, match="lowrank_dense_ref"):
        load_checkpoint(ckpt_on, bare_model=off_model, optimizer=off, scheduler=None)


@pytest.mark.parametrize("state,ny", [("fp32", "dense"), ("compact", "resid8")])
def test_dense_ref_off_is_bitwise_default(state, ny):
    from tests.test_lowrank_sketch_stride import _state_tensors
    m0, o0 = _opt(dense=False, state=state, ny=ny)
    m1, o1 = _opt(dense=False, state=state, ny=ny, lowrank_dense_ref=False, lowrank_dense_damping=None)
    for m, o in ((m0, o0), (m1, o1)):
        _run(m, o, 1, 6); _force(o); _run(m, o, 7, 10); _force(o); _run(m, o, 11, 12)
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)
    t0, t1 = _state_tensors(o0), _state_tensors(o1)
    assert t0.keys() == t1.keys()
    for key in t0:
        assert torch.equal(t0[key], t1[key]), key
    names = tuple(f"lr{x}_" for x in LR.DENSE_STATE)
    assert not any(k.startswith(names) for st in o1.pair_state.values() for k in st)     # no new state registered
    assert not any(x in s for s in o1._lr_store.values() for x in LR.DENSE_STATE)


@pytest.mark.parametrize("kw,match", [
    (dict(lowrank_diag_mm=True), "mutually exclusive"),
    (dict(precond="product"), "lowrank_dense_ref requires.*precond='one-sided'"),
    (dict(lowrank_floor_ref="lambda_max"), "lowrank_dense_ref requires.*lowrank_floor_ref='diag_max'"),
    (dict(lowrank_refresh_core="ns"), "lowrank_dense_ref requires.*lowrank_refresh_core='eigh'"),
    (dict(cw_lowp_gemms="sketch"), "lowrank_dense_ref requires.*cw_lowp_gemms=''"),
    (dict(lowrank_dense_damping=0.0), "lowrank_dense_ref requires.*lowrank_dense_damping > 0"),
])
def test_dense_ref_refuses_unsupported_configurations(kw, match):
    with pytest.raises(ValueError, match=match):
        _opt(**kw)


def test_dense_ref_refuses_damping_without_the_flag_and_the_compiled_step():
    with pytest.raises(ValueError, match="lowrank_dense_damping is a lowrank_dense_ref"):
        _opt(dense=False, lowrank_dense_damping=1e-3)
    _, o = _opt()
    with pytest.raises(ValueError, match="eager-only"):
        o.enable_step_compile(mode="default", fullgraph=True, static_step=True)


def test_dense_ref_cli_flags_round_trip_and_are_never_dropped():
    from lora_playground.optim import build_optimizer
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    P = make_parser()
    a = P.parse_args([])
    assert a.lowrank_dense_ref is False and a.lowrank_dense_damping is None
    assert P.parse_args(["--lowrank_dense_ref"]).lowrank_dense_ref is True
    assert P.parse_args(["--lowrank_dense_ref", "--no-lowrank_dense_ref"]).lowrank_dense_ref is False
    a = P.parse_args(["--lowrank_dense_ref", "--lowrank_dense_damping", "1e-3"])
    assert a.lowrank_dense_ref is True and a.lowrank_dense_damping == 1e-3
    assert {"lowrank_dense_ref", "lowrank_dense_damping"} <= CONFIG_FIELDS

    def build(**kw):
        torch.manual_seed(0)
        return build_optimizer(Tiny(), optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", lowrank_rank=6, lowrank_oversample=8,
                               lowrank_probe="rademacher", polar_method="polar_express", muon_ns_steps=8, **kw)
    assert build().lowrank_dense_ref is False
    assert build(lowrank_dense_ref=False).lowrank_dense_ref is False
    o = build(lowrank_dense_ref=True, lowrank_dense_damping=1e-3)
    assert o.lowrank_dense_ref is True and o.lowrank_dense_damping == 1e-3 and o._dense_delta() == 1e-3
    assert build(lowrank_dense_ref=True)._dense_delta() == o.delta
    with pytest.raises(ValueError, match="mutually exclusive"):
        build(lowrank_dense_ref=True, lowrank_diag_mm=True)


# ── lowrank_dense_damping_ref / lowrank_dense_power ──────────────────────────────────────────────────────────────────
def _params_after(**kw):
    m, o = _opt(lowrank_refresh_every=4, **kw)
    _run(m, o, 1, 9)
    return [p.detach().clone() for p in m.parameters()], o


def test_dense_defaults_are_bitwise_the_explicit_max_ref_power_one_run():
    pa, oa = _params_after()
    pb, ob = _params_after(lowrank_dense_damping_ref="max", lowrank_dense_power=1.0)
    assert all(torch.equal(a, b) for a, b in zip(pa, pb))
    assert all(torch.equal(sa["Th"], sb["Th"]) for sa, sb in zip(oa._lr_store.values(), ob._lr_store.values()))
    assert not any("dde" in s for s in oa._lr_store.values())         # no new state at the defaults


def _psd_td(d, seed):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(3 * d, d, generator=g) * (0.2 + torch.rand(d, generator=g))
    return (X.T @ X / (3 * d)).float()


def test_dense_mean_ref_delta_eff_is_c_mean_over_max_and_enters_c_and_d_t():
    c = 0.45
    m, o = _opt(lowrank_dense_damping=c, lowrank_dense_damping_ref="mean")
    n = 0
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        d = s["Td"].shape[-1]
        Td = _psd_td(d, 7 + j)
        s["Td"][j].copy_(Td)
        o._dense_refresh(s, [j])
        dg = Td.diagonal().double()
        de = c * dg.mean() / dg.max()
        torch.testing.assert_close(s["dde"][j].double(), de, rtol=1e-6, atol=0)
        # the realized metric is the max-ref formula at δ = δ_eff (C and D_t both): at q = diag Td, (Td + θ I) / τ
        o.pair_state[i][dkey].copy_(Td.diagonal())
        real = o.realized_dside_metric(i, side)
        ref = _dense_metric_ref(Td.double(), Td.diagonal().double(), de.item())
        assert _rel(real, ref) < 1e-4
        theta = c * dg.mean()
        assert _rel(real, (Td.double() + theta * torch.eye(d, dtype=torch.float64)) / dg.max()) < 1e-4
        # D_t's damping is the stored δ_eff, not c and not the live mean
        q = torch.stack([o.pair_state[x][dkey].float() for x in idxs]) * (1 + torch.rand(len(idxs), d))
        Dih = o._rdinv_side(list(idxs), side, q)[j]
        torch.testing.assert_close(Dih, (q[j] / q[j].max() + s["dde"][j]).rsqrt(), rtol=1e-6, atol=0)
        n += 1
    assert n >= 2


def test_dense_mean_ref_before_the_first_refresh_uses_the_live_mean():
    c = 0.45
    m, o = _opt(lowrank_dense_damping=c, lowrank_dense_damping_ref="mean")
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        assert bool(s["dde"].isnan().all())
        q = 0.01 + torch.rand(len(idxs), s["Td"].shape[-1])
        mx = q.amax(-1, keepdim=True)
        torch.testing.assert_close(o._rdinv_side(list(idxs), side, q),
                                   (q / mx + c * q.mean(-1, keepdim=True) / mx).rsqrt(), rtol=1e-6, atol=0)
    _run(m, o, 1, 3)
    assert all(bool(torch.isfinite(p).all()) for p in m.parameters())


def test_dense_trace_ref_theta_is_c_trace_and_scales_with_width():
    """damping_ref="trace": θ = c · tr(Td), so θ / (tr Td / d) = c · d (e.g. c = 1 / n_eff gives d / n_eff)."""
    c = 1e-3
    m, o = _opt(lowrank_dense_damping=c, lowrank_dense_damping_ref="trace")
    n = 0
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        d = s["Td"].shape[-1]
        Td = _psd_td(d, 11 + j)
        s["Td"][j].copy_(Td)
        o._dense_refresh(s, [j])
        dg = Td.diagonal().double()
        torch.testing.assert_close(s["dde"][j].double(), c * dg.sum() / dg.max(), rtol=1e-6, atol=0)
        o.pair_state[i][dkey].copy_(Td.diagonal())
        real = o.realized_dside_metric(i, side)
        theta = c * dg.sum()
        assert _rel(real, (Td.double() + theta * torch.eye(d, dtype=torch.float64)) / dg.max()) < 1e-4
        n += 1
    assert n >= 2
    # before the first refresh D_t uses the live c · Σq
    m, o = _opt(lowrank_dense_damping=c, lowrank_dense_damping_ref="trace")
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        q = 0.01 + torch.rand(len(idxs), s["Td"].shape[-1])
        mx = q.amax(-1, keepdim=True)
        torch.testing.assert_close(o._rdinv_side(list(idxs), side, q),
                                   (q / mx + c * q.sum(-1, keepdim=True) / mx).rsqrt(), rtol=1e-6, atol=0)
    from lora_playground.train import make_parser
    a = make_parser().parse_args(["--lowrank_dense_ref", "--lowrank_dense_damping_ref", "trace"])
    assert a.lowrank_dense_damping_ref == "trace"


@pytest.mark.parametrize("p", [0.5, 1.0, 1.7])
def test_dense_power_realizes_the_metric_power(p):
    delta = 0.05
    m, o = _opt(lowrank_dense_damping=delta, lowrank_dense_power=p)
    _, o1 = _opt(lowrank_dense_damping=delta)
    n = 0
    for (idxs, gkey, side, dkey, s, j, i), (_, _, _, _, s1, _, _) in zip(_members(o), _members(o1)):
        d = s["Td"].shape[-1]
        Td = _psd_td(d, 11 + j)
        s["Td"][j].copy_(Td); s1["Td"][j].copy_(Td)
        o._dense_refresh(s, [j]); o1._dense_refresh(s1, [j])
        if p == 1.0:
            assert torch.equal(s["Th"][j], s1["Th"][j])          # p = 1 is the current code bit for bit
        # Th = C^-p/2 - I against the float64 matrix power of the same C
        Tq = Td.double()
        tau = Tq.diagonal().max()
        Dr = Tq.diagonal() / tau + delta
        C = (Tq / tau + delta * torch.eye(d, dtype=torch.float64)) / (Dr.sqrt()[:, None] * Dr.sqrt()[None, :])
        lam, V = torch.linalg.eigh(C)
        ref = (V * lam.pow(-0.5 * p)) @ V.T - torch.eye(d, dtype=torch.float64)
        assert _rel(s["Th"][j].double() + torch.eye(d, dtype=torch.float64),
                    ref + torch.eye(d, dtype=torch.float64)) < 1e-5
        # realized metric D_t^1/2 C^p D_t^1/2
        o.pair_state[i][dkey].copy_(Td.diagonal())
        Dt = (Tq.diagonal() / tau + delta)
        Cp = (V * lam.pow(p)) @ V.T
        assert _rel(o.realized_dside_metric(i, side), Dt.sqrt()[:, None] * Cp * Dt.sqrt()[None, :]) < 1e-4
        n += 1
    assert n >= 2


def test_dense_mean_ref_and_power_refusals_and_cli():
    from lora_playground.train import make_parser
    with pytest.raises(ValueError, match="lowrank_dense_power must be > 0"):
        _opt(lowrank_dense_power=0.0)
    with pytest.raises(ValueError, match="lowrank_dense_damping_ref must be"):
        _opt(lowrank_dense_damping_ref="min")
    with pytest.raises(ValueError, match="are lowrank_dense_ref options"):
        _opt(dense=False, lowrank_dense_damping_ref="mean")
    a = make_parser().parse_args([])
    assert a.lowrank_dense_damping_ref == "max" and a.lowrank_dense_power == 1.0
    a = make_parser().parse_args(["--lowrank_dense_ref", "--lowrank_dense_damping_ref", "mean",
                                  "--lowrank_dense_power", "0.5"])
    assert a.lowrank_dense_damping_ref == "mean" and a.lowrank_dense_power == 0.5
    from lora_playground.optim import build_optimizer
    torch.manual_seed(0)
    o = build_optimizer(Tiny(), optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                        cw_picard_iters=1, precond="one-sided", lowrank_rank=6, lowrank_oversample=8,
                        lowrank_probe="rademacher", polar_method="polar_express", muon_ns_steps=8,
                        lowrank_dense_ref=True, lowrank_dense_damping=0.45, lowrank_dense_damping_ref="mean",
                        lowrank_dense_power=0.5)
    assert o._dense_mean and o.lowrank_dense_power == 0.5 and o.lowrank_dense_damping == 0.45
