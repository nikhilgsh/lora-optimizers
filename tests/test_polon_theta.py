"""lowrank_damping_ref="mean": polon's low-rank d-side metric as the rank-k estimate of the dense mean-mode metric.

Dense (lowrank_dense_ref, damping_ref="mean", damping c):  Q̂ = D_t^1/2 C D_t^1/2,  C = D_r^-1/2 (T/τ + δ_eff I) D_r^-1/2,
D_r = diag T/τ + δ_eff, τ = max diag T, δ_eff = c · mean(diag T)/τ, D_t = q/max q + δ_eff.
Low rank (lowrank_damping_ref="mean", lowrank_damping c):  the "lambda_max" closed form M0 + δ_eff I, M0 = D0^1/2 R̂ D0^1/2,
D0 = q/max q at the refresh, δ_eff = c · mean(D0); live D_t = q/max q + δ_eff (results/polon_theta/DESIGN.md).
At R̂ = R both are (T + θ I)/τ at D_t = D_r, θ = c · tr(T)/d. CPU, tiny tensors; float64 only as the reference."""
import pytest
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_lowrank_refresh_cholqr import PROD, Tiny

C = 0.0712


def _opt(model=None, rank=6, p=8, state="fp32", **kw):
    torch.manual_seed(0)
    m = Tiny() if model is None else model
    for prm in m.parameters():
        nn.init.normal_(prm, std=0.3)
    kw = {**dict(lowrank_probe="rademacher", precond="one-sided", lowrank_refresh_every=10 ** 9), **kw}
    return m, LR(m, lr=1e-2, **PROD, lowrank_rank=rank, lowrank_oversample=p, lowrank_state=state, **kw)


def _mean(**kw):
    return _opt(lowrank_damping_ref="mean", lowrank_damping=C, **kw)


def _grads(m, t):
    g = torch.Generator().manual_seed(1000 + t)
    for prm in m.parameters():
        prm.grad = torch.randn(prm.shape, generator=g) * (1 + torch.arange(prm.shape[-1]) % 5)


def _run(m, o, t0, t1):
    for t in range(t0, t1 + 1):
        _grads(m, t)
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


def _state(o):
    out = {}
    for i, st in o.pair_state.items():
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                out[(i, k)] = v.detach().clone()
    return out


def _rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def _hadamard(d):
    H = torch.ones(1, 1, dtype=torch.float64)
    while H.shape[0] < d:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / d ** 0.5


def _step_op(o, idxs, side, dkey, j):
    """S Sᵀ of the operator the step applies on this side: S = D_t^-1/2 R̂^-1/2 (A: right; B: left, transposed)."""
    d = o.pair_state[idxs[j]][dkey].shape[0]
    lr = o._lowrank_group(list(idxs))
    Dih = o._rdinv_side(list(idxs), side, torch.stack([o.pair_state[x][dkey].float() for x in idxs]))[j]
    eye = torch.eye(d).unsqueeze(0).expand(len(idxs), d, d)
    z = eye * Dih.unsqueeze(0).unsqueeze(-1)
    S = (LR._lowrank_isqrt(lr, "A", z) if side == "A" else LR._lowrank_isqrt(lr, "B", z).transpose(-2, -1))[j]
    o._lr_cache = {}
    S = S.double()
    return S @ S.T


# ── (a) default bitwise ──────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("state", ["fp32", "compact"])
def test_default_max_is_bitwise_the_flagless_run(state):
    runs = []
    for kw in ({}, dict(lowrank_damping_ref="max", lowrank_damping=None)):
        m, o = _opt(state=state, lowrank_refresh_every=4, **kw)
        _run(m, o, 1, 6); _force(o); _run(m, o, 7, 10)
        runs.append((m, o))
    (m0, o0), (m1, o1) = runs
    assert all(torch.equal(a, b) for a, b in zip(m0.parameters(), m1.parameters()))
    t0, t1 = _state(o0), _state(o1)
    assert t0.keys() == t1.keys()
    assert all(torch.equal(t0[k], t1[k]) for k in t0), [k for k in t0 if not torch.equal(t0[k], t1[k])]
    assert not o1._lf_on and o1.lowrank_floor_ref == "diag_max"
    assert not any(k.startswith(("lrlde_", "lrF")) for st in o1.pair_state.values() for k in st)


# ── (b) the key equivalence: full-rank sketch on an exact T = dense mean operator ───────────────────────────────────
def test_full_rank_mean_operator_equals_the_dense_mean_operator():
    """T = Dg^1/2 R Dg^1/2 with R unit-diagonal (Hadamard columns, Σ(K - 1) = 0, 20 non-unit eigenvalues). The low-rank
    refresh is fed the exact sketch Y = R Om with a full probe (l = d, k = d - 2 >= 20, fp32 state: no int8 U), so its
    R̂ = R to the Nyström shift; its operator must then equal the dense mean-mode operator at the same c."""
    d, kt = 64, 20
    g = torch.Generator().manual_seed(3)
    U0 = _hadamard(d)[:, 1:1 + kt]
    a = 0.05 + 0.9 * torch.rand(kt // 2, generator=g, dtype=torch.float64)
    K0 = torch.cat([1 + a, 1 - a])                  # Σ (K - 1) = 0  ->  diag R = 1; λ in [0.05, 1.95]
    R = torch.eye(d, dtype=torch.float64) + (U0 * (K0 - 1)) @ U0.T
    torch.testing.assert_close(R.diagonal(), torch.ones(d, dtype=torch.float64))
    Dg = 0.02 + torch.rand(d, generator=g, dtype=torch.float64) ** 3            # spread diagonal: mean/max << 1
    T = Dg.sqrt()[:, None] * R * Dg.sqrt()[None, :]
    tau = Dg.max()
    de = C * Dg.mean() / tau                                                    # δ_eff
    ref = T / tau + de * torch.eye(d, dtype=torch.float64)                      # (T + θ I) / τ
    assert de > 1e-3

    _, lo = _mean(rank=d - 2, p=2)
    _, dn = _opt(lowrank_dense_ref=True, lowrank_dense_damping_ref="mean", lowrank_dense_damping=C)
    n = 0
    for (idxs, gkey, side, dkey, s, j, i), (_, _, _, _, sd, _, i2) in zip(_members(lo), _members(dn)):
        if s["Dw"].shape[-1] != d:
            continue
        assert s["K"].shape[1] == d - 2 and o_ell(lo, s) == d
        # low rank: q = Dw = Dg (coordinates whitened by diag T), exact sketch of R on the step's own probe
        lo.pair_state[i][dkey].copy_(Dg)
        s["Dw"][j].copy_(Dg)
        Om = lo._probe(lo.pair_state[i], side, lo._U(s)[j], lo._G(s, idxs, side)[j]).double()
        fit = lo._refresh_fit(idxs, [j], side, dkey, s, 1, Y=(R @ Om).float().unsqueeze(0))
        lo._refresh_write(idxs, [j], side, s, 1, *fit)
        lo._lr_cache = {}
        # dense: Td = T, q = diag T
        dn.pair_state[i2][dkey].copy_(Dg)
        sd["Td"][j].copy_(T)
        dn._dense_refresh(sd, [j])
        torch.testing.assert_close(s["lde"][j].double(), de, rtol=1e-6, atol=0)
        torch.testing.assert_close(sd["dde"][j].double(), de, rtol=1e-6, atol=0)
        m_lo, m_dn = lo.realized_dside_metric(i, side), dn.realized_dside_metric(i2, side)
        # (1) the damping algebra is exact given the sketch's R̂ (stored U, K): M0 + δ_eff I, M0 = D0^1/2 R̂ D0^1/2
        U, K = lo._U(s)[j].double(), s["K"][j].double()
        Rh = torch.eye(d, dtype=torch.float64) + (U * (K - 1)) @ U.T
        D0 = Dg / tau
        assert _rel(m_lo, D0.sqrt()[:, None] * Rh * D0.sqrt()[None, :] + de * torch.eye(d, dtype=torch.float64)) < 1e-6
        # (2) what is left is the fp32 Nyström of R (shift 1e-6 ‖Y‖, probe condition number ~180): ~2e-4 here
        assert _rel(Rh, R) < 5e-4
        e_ref, e_dn = _rel(m_lo, ref), _rel(m_lo, m_dn)
        assert e_ref < 5e-4 and e_dn < 5e-4, (e_ref, e_dn)
        assert _rel(m_dn, ref) < 2e-5                     # the dense side: its eigh in fp32
        # the operator the step applies (S Sᵀ = Q̂^-1), low rank vs dense, both in fp32
        op_lo, op_dn = _step_op(lo, idxs, side, dkey, j), _step_op(dn, idxs, side, dkey, j)
        e_op = _rel(op_lo, op_dn)
        assert e_op < 5e-4, e_op
        assert _rel(op_lo, torch.linalg.inv(ref)) < 5e-4
        n += 1
    assert n >= 2


def o_ell(o, s):
    return o._ny_dims(s)[2]


def test_default_polon_is_not_the_dense_metric_on_the_same_exact_t():
    """Control for the test above: polon's default (δ multiplies, D^1/2 R D^1/2) differs from (T + θ I)/τ by far more
    than the equivalence tolerance on the same T, so the equivalence is not a property of any polon run."""
    d, kt = 64, 20
    g = torch.Generator().manual_seed(3)
    U0 = _hadamard(d)[:, 1:1 + kt]
    a = 0.05 + 0.9 * torch.rand(kt // 2, generator=g, dtype=torch.float64)
    K0 = torch.cat([1 + a, 1 - a])
    R = torch.eye(d, dtype=torch.float64) + (U0 * (K0 - 1)) @ U0.T
    Dg = 0.02 + torch.rand(d, generator=g, dtype=torch.float64) ** 3
    T = Dg.sqrt()[:, None] * R * Dg.sqrt()[None, :]
    ref = T / Dg.max() + C * Dg.mean() / Dg.max() * torch.eye(d, dtype=torch.float64)
    _, po = _opt(rank=d - 2, p=2)
    for idxs, gkey, side, dkey, s, j, i in _members(po):
        if s["Dw"].shape[-1] != d:
            continue
        po.pair_state[i][dkey].copy_(Dg)
        s["Dw"][j].copy_(Dg)
        Om = po._probe(po.pair_state[i], side, po._U(s)[j], po._G(s, idxs, side)[j]).double()
        fit = po._refresh_fit(idxs, [j], side, dkey, s, 1, Y=(R @ Om).float().unsqueeze(0))
        po._refresh_write(idxs, [j], side, s, 1, *fit)
        po._lr_cache = {}
        assert _rel(po.realized_dside_metric(i, side), ref) > 1e-2
        return
    raise AssertionError("no d = 64 member")


# ── (c) δ_eff stored = c · mean / max, used by the live D_t; live mean before the first refresh ─────────────────────
def test_delta_eff_is_c_mean_over_max_of_the_refresh_q_and_drives_the_live_diagonal():
    m, o = _mean(lowrank_refresh_every=4)
    for idxs, gkey, side, dkey, s, j, i in _members(o):        # before any refresh: NaN, live c · mean q / max q
        assert bool(s["lde"].isnan().all())
        q = 0.01 + torch.rand(len(idxs), s["Dw"].shape[-1])
        mx = q.amax(-1, keepdim=True)
        torch.testing.assert_close(o._rdinv_side(list(idxs), side, q),
                                   (q / mx + C * q.mean(-1, keepdim=True) / mx).rsqrt(), rtol=1e-6, atol=0)
    _run(m, o, 1, 9)                                            # refreshes at the cadence (stagger 1)
    assert all(bool(torch.isfinite(p).all()) for p in m.parameters())
    n = 0
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        assert int(s["nref"][j]) >= 1
        Dw = s["Dw"][j].double()                                 # = the raw q that refresh whitened by
        torch.testing.assert_close(s["lde"][j].double(), C * Dw.mean() / Dw.max(), rtol=1e-6, atol=0)
        assert o.pair_state[i][f"lrlde_{side}"].data_ptr() == s["lde"][j].data_ptr()      # serialized view
        # the live D_t uses the stored δ_eff, not the live mean of a later q
        q = torch.stack([o.pair_state[x][dkey].float() for x in idxs]) * (1 + torch.rand(len(idxs), Dw.shape[0]))
        torch.testing.assert_close(o._rdinv_side(list(idxs), side, q)[j], (q[j] / q[j].max() + s["lde"][j]).rsqrt(),
                                   rtol=1e-6, atol=0)
        # and E^1/2 of the refit is formed at the same c
        torch.testing.assert_close(o._lf_c(s)[j], s["lde"][j])
        n += 1
    assert n >= 6


def test_mean_checkpoint_round_trips_and_is_refused_without_the_flag(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper
    src_model = _PeftLikeWrapper(Tiny())
    _, src = _mean(model=src_model.inner, lowrank_refresh_every=4)
    _run(src_model.inner, src, 1, 9)
    ck = ckpt_dir_for_step(tmp_path / "m", step=9)
    save_checkpoint(ck, bare_model=src_model, optimizer=src, scheduler=None, step=9, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    re_model = _PeftLikeWrapper(Tiny())
    _, re = _mean(model=re_model.inner, lowrank_refresh_every=4)
    load_checkpoint(ck, bare_model=re_model, optimizer=re, scheduler=None)
    _equal_state(src, re)
    _run(src_model.inner, src, 10, 13); _run(re_model.inner, re, 10, 13)
    _equal_state(src, re)
    for kw in ({}, dict(lowrank_floor_ref="lambda_max")):
        off_model = _PeftLikeWrapper(Tiny())
        _, off = _opt(model=off_model.inner, lowrank_refresh_every=4, **kw)
        with pytest.raises(ValueError, match="lowrank_damping_ref='mean'"):
            load_checkpoint(ck, bare_model=off_model, optimizer=off, scheduler=None)


def test_mean_resumed_from_a_lambda_max_checkpoint_refits_at_delta_eff(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _PeftLikeWrapper
    src_model = _PeftLikeWrapper(Tiny())
    _, src = _opt(model=src_model.inner, lowrank_refresh_every=4, lowrank_floor_ref="lambda_max")
    _run(src_model.inner, src, 1, 9)
    ck = ckpt_dir_for_step(tmp_path / "lm", step=9)
    save_checkpoint(ck, bare_model=src_model, optimizer=src, scheduler=None, step=9, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    dst_model = _PeftLikeWrapper(Tiny())
    _, dst = _mean(model=dst_model.inner, lowrank_refresh_every=4)
    load_checkpoint(ck, bare_model=dst_model, optimizer=dst, scheduler=None)
    dst._lf_sync()
    for idxs, gkey, side, dkey, s, j, i in _members(dst):
        Dw = s["Dw"][j].double()
        torch.testing.assert_close(s["lde"][j].double(), C * Dw.mean() / Dw.max(), rtol=1e-6, atol=0)


# ── (d) CLI round trip and refusals ──────────────────────────────────────────────────────────────────────────────────
def test_cli_round_trip_build_and_refusals():
    from lora_playground.optim import build_optimizer
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    P = make_parser()
    a = P.parse_args([])
    assert a.lowrank_damping_ref == "max" and a.lowrank_damping is None
    a = P.parse_args(["--lowrank_damping_ref", "mean", "--lowrank_damping", "0.0712"])
    assert a.lowrank_damping_ref == "mean" and a.lowrank_damping == 0.0712
    assert {"lowrank_damping_ref", "lowrank_damping"} <= CONFIG_FIELDS

    def build(**kw):
        torch.manual_seed(0)
        return build_optimizer(Tiny(), optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", lowrank_rank=6, lowrank_oversample=8,
                               lowrank_probe="rademacher", polar_method="polar_express", muon_ns_steps=8, **kw)
    o = build(lowrank_damping_ref=a.lowrank_damping_ref, lowrank_damping=a.lowrank_damping)
    assert o.lowrank_damping_ref == "mean" and o.lowrank_damping == 0.0712 and o._lfm and o._lf_on
    assert o.lowrank_floor_ref == "damp_mean"
    d = build()
    assert d.lowrank_damping_ref == "max" and d.lowrank_damping is None and not d._lf_on
    with pytest.raises(ValueError, match="needs lowrank_damping = c > 0"):
        build(lowrank_damping_ref="mean")
    with pytest.raises(ValueError, match="needs lowrank_damping = c > 0"):
        build(lowrank_damping_ref="mean", lowrank_damping=0.0)
    with pytest.raises(ValueError, match="lowrank_damping is a lowrank_damping_ref='mean' option"):
        build(lowrank_damping=0.1)
    with pytest.raises(ValueError, match="leave lowrank_floor_ref='diag_max'"):
        build(lowrank_damping_ref="mean", lowrank_damping=0.1, lowrank_floor_ref="lambda_max")
    with pytest.raises(ValueError, match="dense reference has its own"):
        build(lowrank_damping_ref="mean", lowrank_damping=0.1, lowrank_dense_ref=True)
    with pytest.raises(ValueError, match="lowrank_damping_ref must be"):
        build(lowrank_damping_ref="trace", lowrank_damping=0.1)
    with pytest.raises(SystemExit):
        P.parse_args(["--lowrank_damping_ref", "trace"])
