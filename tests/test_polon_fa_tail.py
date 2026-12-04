"""lowrank_fa_tail: polon's d-side metric as a diagonal tail Ψ (floored at θ) plus the rank-k head, estimating
Σ* = T + θ I (θ = c · mean diag T, in units of max diag T) by one factor-analysis alternation per refresh
(block comment above LowRankCurvatureWhitenLoRA._fa_init; results/polon_fa_tail/DESIGN.md).

Reference (float64, dense, x = diag T / τ, T_r = T / τ, τ = max diag T): from Ψ = x + θ,
    S = Ψ^-1/2 (T_r + θ I) Ψ^-1/2 = V diag(λ) Vᵀ,  the k of largest λ - 1 - log λ: U, κ,
    h = Ψ ∘ Σ_j U_·j² (κ_j - 1),  Σ̂ = Ψ_new + Ψ^1/2 U (κ - I) Uᵀ Ψ^1/2,  Ψ_new = max(x + θ - h, θ).
CPU, tiny tensors; float64 only as the reference."""
import pytest
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_lowrank_refresh_cholqr import PROD, Tiny
from tests.test_polon_theta import _force, _grads, _members, _run, _state, _step_op

C = 0.0712


def _opt(model=None, rank=6, p=8, state="fp32", **kw):
    torch.manual_seed(0)
    m = Tiny() if model is None else model
    for prm in m.parameters():
        nn.init.normal_(prm, std=0.3)
    kw = {**dict(lowrank_probe="rademacher", precond="one-sided", lowrank_refresh_every=10 ** 9), **kw}
    return m, LR(m, lr=1e-2, **PROD, lowrank_rank=rank, lowrank_oversample=p, lowrank_state=state, **kw)


def _fa(**kw):
    return _opt(lowrank_damping_ref="mean", lowrank_damping=C, lowrank_fa_tail=True, **kw)


def _rel(a, b):
    return ((a - b).norm() / b.norm()).item()


# ── (1) default off is bitwise the flagless run ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("state", ["fp32", "compact"])
@pytest.mark.parametrize("base", [{}, dict(lowrank_damping_ref="mean", lowrank_damping=C)])
def test_flag_off_is_bitwise_the_flagless_run(state, base):
    runs = []
    for kw in (dict(base), dict(base, lowrank_fa_tail=False)):
        m, o = _opt(state=state, lowrank_refresh_every=4, **kw)
        _run(m, o, 1, 6); _force(o); _run(m, o, 7, 10)
        runs.append((m, o))
    (m0, o0), (m1, o1) = runs
    assert all(torch.equal(a, b) for a, b in zip(m0.parameters(), m1.parameters()))
    t0, t1 = _state(o0), _state(o1)
    assert t0.keys() == t1.keys()
    assert all(torch.equal(t0[k], t1[k]) for k in t0 if not t0[k].isnan().any()), \
        [k for k in t0 if not torch.equal(t0[k], t1[k])]
    assert not o1._fa and o1.lowrank_floor_ref == ("damp_mean" if base else "diag_max")
    assert not any(k.startswith(("lrfah_", "lrfat_")) for st in o1.pair_state.values() for k in st)


# ── (2) fixed T, full-rank exact sketch: the refresh iterates the dense FA alternation to its fixed point ───────────
def _fa_problem(d=64, kt=6, scale=3.7):
    """T = scale (Ψ0 + L Lᵀ): Σ* = T + θ I is an exact rank-kt factor model, tail Ψ0 + θ (x units)."""
    g = torch.Generator().manual_seed(5)
    Psi0 = 0.05 + torch.rand(d, generator=g, dtype=torch.float64) ** 2
    L = torch.randn(d, kt, generator=g, dtype=torch.float64) * torch.linspace(0.3, 1.2, kt, dtype=torch.float64)
    T = scale * (torch.diag(Psi0) + L @ L.T)
    tau = T.diagonal().max()
    return T, tau, scale * Psi0 / tau


def _ref_step(Tr, x, th, Psi, k):
    d = x.numel()
    s = Psi.sqrt()
    lam, V = torch.linalg.eigh((Tr + th * torch.eye(d, dtype=torch.float64)) / s[:, None] / s[None, :])
    sel = torch.argsort(lam - 1 - lam.log(), descending=True)[:k]
    U, kap = V[:, sel], lam[sel]
    new = torch.maximum(x + th - Psi * (U ** 2 * (kap - 1)).sum(1), th)
    Sig = torch.diag(new) + (s[:, None] * U * (kap - 1)) @ (s[:, None] * U).T
    return new, Sig


def test_full_rank_refreshes_follow_the_dense_fa_alternation_to_its_fixed_point():
    d, kt = 64, 6
    T, tau, tail0 = _fa_problem(d, kt)
    x, Tr = T.diagonal() / tau, T / tau
    th = C * x.mean()
    target = Tr + th * torch.eye(d, dtype=torch.float64)                     # Σ* / τ
    _, o = _fa(rank=kt, p=d - kt)
    n = 0
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        if s["Dw"].shape[-1] != d:
            continue
        assert s["K"].shape[1] == kt and o._ny_dims(s)[2] == d               # full probe: l = d
        o.pair_state[i][dkey].copy_(T.diagonal())
        Psi = x + th                                                          # the reference starts where Ψ is set
        psi_live = o._fa_rdinv(list(idxs), side, T.diagonal().float().unsqueeze(0))[j].double().square().reciprocal()
        torch.testing.assert_close(psi_live, Psi, rtol=1e-6, atol=0)
        bad, skipped = 0, set()
        for it in range(40):
            Dw = s["Dw"][j].double()                                          # the sketch's whitener (raw units)
            Om = o._probe(o.pair_state[i], side, o._U(s)[j], o._G(s, idxs, side)[j]).double()
            Y = (T / Dw.sqrt()[:, None] / Dw.sqrt()[None, :]) @ Om            # the exact sketch of Dw^-1/2 T Dw^-1/2
            fit = o._refresh_fit(idxs, [j], side, dkey, s, it + 1, Y=Y.float().unsqueeze(0))
            o._refresh_write(idxs, [j], side, s, it + 1, *fit)
            o._lr_cache = {}
            # one alternation step from the same Ψ_o (the optimizer's live tail before this refresh)
            one, _ = _ref_step(Tr, x, th, psi_live, kt)
            Psi, Sig = _ref_step(Tr, x, th, Psi, kt)                          # the reference's own trajectory
            psi_opt = s["Dw"][j].double() / T.diagonal().max()
            # fp32 Nyström of a square Rademacher probe: ~2e-2 while S still has λ ≈ 0.04, then ~1e-3 (polon's own
            # sketch precision). A square ±1 probe is occasionally near-singular (cond(Om) ~1e4: the Nyström then
            # returns a spurious negative λ, clamped and KL-selected, as in polon); such a step is not compared, and
            # the next one must return to the reference (the alternation contracts).
            torch.testing.assert_close(s["fat"][j].double(), th, rtol=1e-6, atol=0)
            if torch.linalg.cond(Om).item() > 2e3:
                bad += 1
                skipped.add(it)
            else:
                assert _rel(psi_opt, one) < (3e-2 if it < 3 else 2e-3), (it, _rel(psi_opt, one))
                if it >= 3 and not skipped & set(range(it - 6, it)):     # contraction: ~1e-3 within 6 steps
                    assert _rel(psi_opt, Psi) < 2e-3, (it, _rel(psi_opt, Psi))
            psi_live = o._fa_rdinv(list(idxs), side, T.diagonal().float().unsqueeze(0))[j].double().square().reciprocal()
            torch.testing.assert_close(psi_live, psi_opt, rtol=1e-5, atol=0)    # live Ψ_t = Ψ at an unchanged q
        assert int(s["nref"][j]) == 40 and bad <= 4, bad
        # converged: the reference's own fixed point is the known tail Ψ0 + θ and Σ̂ = Σ*
        assert _rel(Psi, tail0 + th) < 1e-10 and _rel(Sig, target) < 1e-10
        # the optimizer's: tail, applied metric, and the operator the step applies (S Sᵀ = Σ̂^-1)
        assert _rel(psi_opt, tail0 + th) < 1e-3
        m_opt = o.realized_dside_metric(i, side)
        assert _rel(m_opt, target) < 1e-3, _rel(m_opt, target)
        e_op = _rel(_step_op(o, idxs, side, dkey, j), torch.linalg.inv(target))
        assert e_op < 2e-3, e_op
        n += 1
    assert n >= 2


def test_theta_guard_keeps_the_deployed_metric_pd_where_the_unguarded_rule_breaks_it():
    """First refreshes of the fixed-T problem: the KL rule keeps κ ≈ 0.04 heads against the deflated Ψ. The unguarded
    deploy Ψ_new + Ψ_o^1/2 U (κ - I) Uᵀ Ψ_o^1/2 (the dense reference) then has λ_min < θ (here < 0: not PD); the
    optimizer's guarded Σ̂ (K'_j >= θ u'_jᵀ Ψ^-1 u'_j: Σ̂ >= θ along each head direction) stays PD with margin."""
    d, kt = 64, 6
    T, tau, _ = _fa_problem(d, kt)
    x, Tr = T.diagonal() / tau, T / tau
    th = C * x.mean()
    _, o = _fa(rank=kt, p=d - kt)
    worst_ref, worst_opt, n = float("inf"), float("inf"), 0
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        if s["Dw"].shape[-1] != d:
            continue
        o.pair_state[i][dkey].copy_(T.diagonal())
        for it in range(3):
            psi_live = o._fa_rdinv(list(idxs), side, T.diagonal().float().unsqueeze(0))[j].double().square().reciprocal()
            Dw = s["Dw"][j].double()
            Om = o._probe(o.pair_state[i], side, o._U(s)[j], o._G(s, idxs, side)[j]).double()
            Y = (T / Dw.sqrt()[:, None] / Dw.sqrt()[None, :]) @ Om
            o._refresh_write(idxs, [j], side, s, it + 1,
                             *o._refresh_fit(idxs, [j], side, dkey, s, it + 1, Y=Y.float().unsqueeze(0)))
            o._lr_cache = {}
            _, Sig_ref = _ref_step(Tr, x, th, psi_live, kt)                    # unguarded, same Ψ_o
            worst_ref = min(worst_ref, (torch.linalg.eigvalsh(Sig_ref)[0] / th).item())
            m = o.realized_dside_metric(i, side)
            worst_opt = min(worst_opt, (torch.linalg.eigvalsh(m)[0] / th).item())
            n += 1
    assert n >= 6
    assert worst_ref < 0.0, worst_ref                  # the failure the guard exists for (not even PD)
    # per-direction, not global: cross terms between a clamped head and the tail leave λ_min(Σ̂) / θ = 0.89 here
    # (PD with margin, vs < 0 unguarded); an exact Σ̂ ⪰ θ I needs θ as an additive ridge over an undamped FA model
    assert worst_opt > 0.85, worst_opt
    assert any(float(v[5].max()) > 0 for v in o._fa_stats)              # the guard bound


@pytest.mark.parametrize("p", [10, 58])
def test_head_diagonal_never_exceeds_diag_t_on_an_exact_factor_model(p):
    """Known factor model (tail Ψ0 + θ well above θ), exact sketch, partial (l = 16) and full (l = 64) probe, 40
    refreshes: the head's raw diagonal h stays below diag T (x + θ - h >= θ, measured min 1.17 θ), so the floor never
    binds. A floor-bound coordinate in a run is therefore not produced by the refresh algebra on a factor-model T."""
    d, kt = 64, 6
    T, tau, _ = _fa_problem(d, kt)
    x = T.diagonal() / tau
    th = C * x.mean()
    _, o = _fa(rank=kt, p=p)
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        if s["Dw"].shape[-1] != d:
            continue
        o.pair_state[i][dkey].copy_(T.diagonal())
        for it in range(40):
            Dw = s["Dw"][j].double()
            Om = o._probe(o.pair_state[i], side, o._U(s)[j], o._G(s, idxs, side)[j]).double()
            Y = (T / Dw.sqrt()[:, None] / Dw.sqrt()[None, :]) @ Om
            o._refresh_write(idxs, [j], side, s, it + 1,
                             *o._refresh_fit(idxs, [j], side, dkey, s, it + 1, Y=Y.float().unsqueeze(0)))
            o._lr_cache = {}
            h = s["fah"][j].double()
            assert bool((x + th - h >= 1.1 * th).all()), (it, ((x + th - h) / th).min().item())
        return
    raise AssertionError("no d = 64 member")


def test_floor_binds_where_the_head_explains_more_than_the_diagonal():
    """A coordinate whose head share exceeds x_i + θ sits exactly at θ (never below)."""
    d, kt = 64, 6
    T, tau, tail0 = _fa_problem(d, kt)
    T = T - torch.diag(torch.cat([tail0[:8] * tau, torch.zeros(d - 8, dtype=T.dtype)]))   # Heywood: Ψ0 = 0 there
    tau = T.diagonal().max()
    x, Tr = T.diagonal() / tau, T / tau
    th = C * x.mean()
    _, o = _fa(rank=kt, p=d - kt)
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        if s["Dw"].shape[-1] != d:
            continue
        o.pair_state[i][dkey].copy_(T.diagonal())
        for it in range(30):
            Dw = s["Dw"][j].double()
            Om = o._probe(o.pair_state[i], side, o._U(s)[j], o._G(s, idxs, side)[j]).double()
            Y = (T / Dw.sqrt()[:, None] / Dw.sqrt()[None, :]) @ Om
            o._refresh_write(idxs, [j], side, s, it + 1,
                             *o._refresh_fit(idxs, [j], side, dkey, s, it + 1, Y=Y.float().unsqueeze(0)))
            o._lr_cache = {}
            psi = s["Dw"][j].double() / T.diagonal().max()
            assert bool((psi >= th * (1 - 1e-6)).all())
        assert bool((psi <= th * (1 + 1e-6)).any())                           # the floor binds somewhere
        stats = o._fa_stats
        assert stats and min(float(v[1].min()) for v in stats) >= 1 - 1e-6
        assert max(float(v[3].max()) for v in stats) > 0
        o._fa_emit(5)
        return
    raise AssertionError("no d = 64 member")


# ── (3) Ψ >= θ always: stored tail and live diagonal, over a training run ───────────────────────────────────────────
@pytest.mark.parametrize("state", ["fp32", "compact"])
def test_tail_never_below_theta_in_a_run(state, capsys):
    m, o = _fa(state=state, lowrank_refresh_every=3)
    for t in range(1, 16):
        _grads(m, t)
        o.step()
        for idxs, gkey, side, dkey, s, j, i in _members(o):
            q = torch.stack([o.pair_state[x][dkey].float() for x in idxs])
            psi = o._fa_rdinv(list(idxs), side, q).square().reciprocal()            # live Ψ_t (x units)
            th = torch.where(s["fat"].isnan(), C * (q / q.amax(-1, keepdim=True)).mean(-1), s["fat"])
            assert bool((psi >= th.unsqueeze(-1) * (1 - 1e-6)).all())
            if int(s["nref"][j]) > 0:
                Dw = s["Dw"][j] / s["Dw"][j].new_tensor(1.0)
                assert bool(torch.isfinite(s["K"][j]).all()) and float(s["K"][j].min()) >= 1e-8
                assert bool(torch.isfinite(Dw).all())
    assert all(bool(torch.isfinite(p).all()) for p in m.parameters())
    assert all(int(s["nref"].min()) >= 1 for s in o._lr_store.values())
    out = capsys.readouterr().out
    assert '"event": "fa_tail_refresh"' in out


def test_dw_is_the_tail_and_u_is_orthonormal_after_a_refresh():
    m, o = _fa(lowrank_refresh_every=3)
    _run(m, o, 1, 7)
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        q = o.pair_state[i][dkey].float()
        psi = o._fa_psi(s["fat"][j:j + 1], s["fah"][j:j + 1], q.unsqueeze(0))[0]
        U = o._U(s)[j].double()
        torch.testing.assert_close(U.T @ U, torch.eye(U.shape[1], dtype=torch.float64), atol=2e-5, rtol=0)
        # Dw is Ψ at the member's last refresh (raw units); q has moved since, so compare in shape only
        assert bool((s["Dw"][j] > 0).all()) and bool(torch.isfinite(psi).all())


# ── (4) checkpoint round trip; refused without the flag ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("state", ["fp32", "compact"])
def test_checkpoint_round_trips_and_is_refused_without_the_flag(tmp_path, state):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper
    src_model = _PeftLikeWrapper(Tiny())
    _, src = _fa(model=src_model.inner, state=state, lowrank_refresh_every=4)
    _run(src_model.inner, src, 1, 9)
    assert all(not bool(s["fat"].isnan().any()) for s in src._lr_store.values())
    ck = ckpt_dir_for_step(tmp_path / "fa", step=9)
    save_checkpoint(ck, bare_model=src_model, optimizer=src, scheduler=None, step=9, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    re_model = _PeftLikeWrapper(Tiny())
    _, re = _fa(model=re_model.inner, state=state, lowrank_refresh_every=4)
    load_checkpoint(ck, bare_model=re_model, optimizer=re, scheduler=None)
    _equal_state(src, re)
    for idxs, gkey, side, dkey, s, j, i in _members(re):          # the loaded values reach the store the step reads
        assert re.pair_state[i][f"lrfah_{side}"].data_ptr() == s["fah"][j].data_ptr()
        assert torch.equal(s["fat"][j], src._lr_store[(gkey, side)]["fat"][j])
    _run(src_model.inner, src, 10, 13); _run(re_model.inner, re, 10, 13)
    _equal_state(src, re)
    for kw in ({}, dict(lowrank_damping_ref="mean", lowrank_damping=C)):
        off_model = _PeftLikeWrapper(Tiny())
        _, off = _opt(model=off_model.inner, state=state, lowrank_refresh_every=4, **kw)
        with pytest.raises(ValueError, match="lowrank_fa_tail"):
            load_checkpoint(ck, bare_model=off_model, optimizer=off, scheduler=None)


# ── CLI round trip and refusals ──────────────────────────────────────────────────────────────────────────────────
def test_cli_round_trip_build_and_refusals():
    from lora_playground.optim import build_optimizer
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    P = make_parser()
    assert P.parse_args([]).lowrank_fa_tail is False
    a = P.parse_args(["--lowrank_damping_ref", "mean", "--lowrank_damping", "0.1", "--lowrank_fa_tail"])
    assert a.lowrank_fa_tail is True
    assert P.parse_args(["--lowrank_fa_tail", "--no-lowrank_fa_tail"]).lowrank_fa_tail is False
    assert "lowrank_fa_tail" in CONFIG_FIELDS

    def build(**kw):
        torch.manual_seed(0)
        return build_optimizer(Tiny(), optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, lowrank_rank=6, lowrank_oversample=8, lowrank_probe="rademacher",
                               polar_method="polar_express", muon_ns_steps=8, **{"precond": "one-sided", **kw})
    o = build(lowrank_damping_ref=a.lowrank_damping_ref, lowrank_damping=a.lowrank_damping,
              lowrank_fa_tail=a.lowrank_fa_tail)
    assert o._fa and o.lowrank_fa_tail and o.lowrank_floor_ref == "fa_tail" and not o._lf_on and not o._lfm
    off = build(lowrank_damping_ref="mean", lowrank_damping=0.1, lowrank_fa_tail=False)
    assert not off._fa and off.lowrank_floor_ref == "damp_mean"
    with pytest.raises(ValueError, match="lowrank_fa_tail requires lowrank_damping_ref='mean'"):
        build(lowrank_fa_tail=True)
    with pytest.raises(ValueError, match="lowrank_floor_ref='diag_max'"):          # refused before _fa_init
        build(lowrank_damping_ref="mean", lowrank_damping=0.1, lowrank_fa_tail=True, lowrank_refresh_core="ns")
    with pytest.raises(ValueError, match="lowrank_fa_tail requires .*precond='one-sided'"):
        build(lowrank_damping_ref="mean", lowrank_damping=0.1, lowrank_fa_tail=True, precond="product")
