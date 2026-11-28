"""Options of lowrank_track="oi" (the linear criterion's per-update rule on the d side of LowRankCurvatureWhitenLoRA;
docs/notes/dside_metric_coherent.md): lowrank_track_diag (the criterion's diagonal, per update, the replay's "adf_fD"
step with the derived guard), lowrank_track_start="first" (no sketch at all), lowrank_track_log_every (held-out scale
and the selection scan, logged only), and the diagnostic lowrank_level_scale. CPU, tiny tensors; float64 only as
reference (the replay's own `adf_step`)."""
import importlib.util
import json
import pathlib

import pytest
import torch

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_dense_ref import _members, _opt, _run
from tests.test_lowrank_refresh_cholqr import Tiny
from tests.test_lowrank_sketch_stride import _state_tensors
from tests.test_track_oi import CB, D, K, R, _feed, _oi, _one, _spiked

_spec = importlib.util.spec_from_file_location(
    "online_linear", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "diag" / "online_linear.py")
online_linear = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(online_linear)


def _block(t, half):
    g = torch.Generator().manual_seed(1000 + t)
    return (torch.randn(R, D, generator=g) @ half).double() / R ** 0.5       # side A's rows Z = g_A / sqrt(r)


def _nm(o, side):
    return f"{o._oi_names[0]}.{side}"


def _same_params(ma, mb):
    return all(torch.equal(a, b) for a, b in zip(ma.parameters(), mb.parameters()))


# ── lowrank_track_diag ──────────────────────────────────────────────────────────────────────────────────────────────
def test_diag_update_is_the_replays_adf_step_with_the_curvature_scaled_diagonal():
    """Two consecutive updates against `adf_step` (online_linear.py:64-119) with blocks U, K, ℓ, D, F (the step in
    log D divided by the diagonal of H) and diagonal K, order "jacobi", U step "orth", in float64. The guard does not
    bind on this stream, so the step is the replay's exactly."""
    m, o = _one(lowrank_track_diag=True, lowrank_track_log_every=1)
    T, half = _spiked()
    _feed(m, o, half, 1, 64)
    st = o._lr_store[((D, D), "A")]
    assert bool((st["oion"] == 1).all()) and bool((st["oiD"] == 0).all())      # handed over; the diagonal not set yet
    q = o.pair_state[0]["Q"].double().clone()
    ref = dict(D=(q + 1e-4 * q.max()) / (1 - CB ** 64), U=st["oiU"][0].double().clone(),
               M=torch.diag(st["oiK"][0].double()), ell=st["oil"][0].item(), n=0, step_sq=0.0)
    for t in (65, 66):
        _feed(m, o, half, t, t)
        online_linear.adf_step(ref, _block(t, half), CB, "UKlDFd", "jacobi", "orth")
        torch.testing.assert_close(st["oiD"][0].double(), ref["D"], rtol=2e-5, atol=0)
        torch.testing.assert_close(st["oiK"][0].double(), ref["M"].diagonal(), rtol=2e-5, atol=0)
        assert st["oil"][0].item() == pytest.approx(ref["ell"], rel=2e-5)
        torch.testing.assert_close(st["oiU"][0].double(), ref["U"], rtol=0, atol=5e-6)
        assert o.last_track_oi["guard_frac"][_nm(o, "A")] == 0.0
    # the step applies the tracker's diagonal (up to the immaterial scale) with the tracked pair at its level
    o._lr_cache = {}
    Dm, U, Kd = o.applied_dside_factors(0, "A")
    torch.testing.assert_close(Dm / Dm.max(), st["oiD"][0] / st["oiD"][0].max(), rtol=1e-5, atol=0)
    torch.testing.assert_close(Kd, st["oiK"][0] / st["oil"][0])
    assert not torch.allclose(Dm / Dm.max(), (q / q.max() + 1e-4).float() / (1 + 1e-4), rtol=1e-3)


def test_diag_stationary_stream_satisfies_the_theorems_conditions():
    """Fixed point on a stationary stream, Theorem 2: (Y C)_jj = 1 for every j (d), K_i = u_iᵀ C u_i and
    ℓ = tr(P C) / (d - k) (a), with C = D^-1/2 T D^-1/2 at the tracker's own diagonal; hence tr(Y C) = d."""
    T, half = _spiked()
    m, o = _one(lowrank_track_diag=True, lowrank_track_log_every=100)
    _feed(m, o, half, 1, 1500)
    for side in ("A", "B"):
        st = o._lr_store[((D, D), side)]
        Dd, U = st["oiD"][0].double(), st["oiU"][0].double()
        Kt, l = st["oiK"][0].double(), st["oil"][0].double()
        C = T / (Dd.sqrt()[:, None] * Dd.sqrt()[None, :])
        Y = (torch.eye(D, dtype=torch.float64) - U @ U.T) / l + (U / Kt) @ U.T
        a = (Y @ C).diagonal()
        assert (a - 1).abs().max() < 0.2 and (a - 1).abs().mean() < 0.05, (a - 1).abs().max()
        assert a.mean().item() == pytest.approx(1.0, abs=0.02)                 # tr(Y C) / d
        Kq = ((C @ U) * U).sum(0)
        torch.testing.assert_close(Kt, Kq, rtol=0.15, atol=0)
        assert l.item() == pytest.approx(((C.diagonal().sum() - Kq.sum()) / (D - K)).item(), rel=0.05)
        assert (U.T @ U - torch.eye(K, dtype=torch.float64)).abs().max() < 1e-5
        # the held-out scale of the last interval: each block against the metric before it
        assert o.last_track_oi["heldout_scale"][_nm(o, side)] == pytest.approx(1.0, abs=0.1)
    # without the diagonal step the same stream leaves (Y C)_jj off 1 by more (the tracker at polon's diagonal)
    m0, o0 = _one()
    _feed(m0, o0, half, 1, 1500)
    st = o0._lr_store[((D, D), "A")]
    dg = T.diagonal()
    C0 = T / dg.max() / ((dg / dg.max() + 1e-4).sqrt()[:, None] * (dg / dg.max() + 1e-4).sqrt()[None, :])
    U, Kt, l = st["oiU"][0].double(), st["oiK"][0].double(), st["oil"][0].double()
    a0 = ((torch.eye(D, dtype=torch.float64) - U @ U.T) / l + (U / Kt) @ U.T) @ C0
    assert (a0.diagonal() - 1).abs().mean() > 2 * (a - 1).abs().mean()


def test_diag_guard_bounds_the_scaled_curvature_and_binds_only_past_the_bound():
    """g_j = max(H_j, ρ h_j) with h_j >= Σ_i |H_ji| gives ρ λ_max(diag(g)^-1 H) <= 1 for the dense curvature
    H = ½ (I + R∘N) of the model (float64 reference), at a state whose diagonal curvature alone would not."""
    torch.manual_seed(0)
    d, k, rho = 24, 4, 0.5
    U = torch.linalg.qr(torch.randn(d, k, dtype=torch.float64)).Q
    Kd, l = torch.tensor([400.0, 90.0, 30.0, 0.05], dtype=torch.float64), 1.0
    P = torch.eye(d, dtype=torch.float64) - U @ U.T
    Rm, N = P / l + (U / Kd) @ U.T, l * P + (U * Kd) @ U.T
    Hf = 0.5 * (torch.eye(d, dtype=torch.float64) + Rm * N)
    Hd = Hf.diagonal()
    h = 0.5 * (1 + ((Rm @ Rm).diagonal() * (N @ N).diagonal()).sqrt())
    assert bool((h >= Hf.abs().sum(1) - 1e-12).all())
    lam = lambda g: torch.linalg.eigvals(Hf / g[:, None]).real.max().item()
    g = torch.maximum(Hd, rho * h)
    assert rho * lam(g) <= 1 + 1e-9 and bool((rho * h > Hd).any())
    # and the optimizer forms the same H_j, h_j: one update at this state, compared through the applied step
    m, o = _one(lowrank_track_diag=True, lowrank_track_log_every=1)
    T, half = _spiked()
    _feed(m, o, half, 1, 66)
    st = o._lr_store[((D, D), "A")]
    U0, K0, l0, D0 = (st[x][0].double().clone() for x in ("oiU", "oiK", "oil", "oiD"))
    K0[-1] = 1e-6 * l0                       # a retained direction far below the level: R_jj N_jj large off its axis
    st["oiK"][0].copy_(K0.float())
    K0 = st["oiK"][0].double().clone()
    _feed(m, o, half, 67, 67)
    Zt = _block(67, half) * D0.rsqrt()
    V = Zt @ U0
    w = 1 / l0
    a = ((w * Zt + (V * (1 / K0 - w)) @ U0.T) * Zt).sum(0)
    lj = (U0 ** 2).sum(1)
    H = 0.5 * (1 + (w * (1 - lj) + (U0 ** 2 / K0).sum(1)) * (l0 * (1 - lj) + (U0 ** 2 * K0).sum(1)))
    hh = 0.5 * (1 + ((w ** 2 * (1 - lj) + (U0 ** 2 / K0 ** 2).sum(1)) * (l0 ** 2 * (1 - lj) + (U0 ** 2 * K0 ** 2).sum(1))).sqrt())
    rho = 1 - CB
    bind = rho * hh > H
    assert bool(bind.any()) and not bool(bind.all())
    Dn = D0 * torch.exp(rho * (a - 1) / torch.maximum(H, rho * hh))
    torch.testing.assert_close(st["oiD"][0].double(), Dn.clamp_min(1e-8 * Dn.max()), rtol=5e-5, atol=0)
    assert o.last_track_oi["guard_frac"][_nm(o, "A")] == pytest.approx(bind.double().mean().item(), abs=1e-6)


def test_nonfinite_tracked_state_stops_the_run():
    m, o = _one(lowrank_track_diag=True)
    T, half = _spiked()
    _feed(m, o, half, 1, 66)
    o._lr_store[((D, D), "A")]["oil"][0] = float("nan")
    with pytest.raises(FloatingPointError, match="nonfinite or nonpositive tracked state at step 67, side A"):
        _feed(m, o, half, 67, 67)


# ── lowrank_track_start="first" ─────────────────────────────────────────────────────────────────────────────────────
def test_first_start_is_the_exact_minimizer_on_the_first_blocks_target_and_uses_no_sketch():
    """Stride 1: the block of step 1 has no pre-block diagonal and is not used; the block of step 2 starts the tracker
    at the top-k eigenpairs of β I + ρ Z̃ᵀZ̃ (float64 eigendecomposition), level by the trace identity."""
    m, o = _one(lowrank_track_start="first")
    T, half = _spiked()
    st = o._lr_store[((D, D), "A")]
    _feed(m, o, half, 1, 1)
    assert bool((st["oion"] == 0).all())
    q = o.pair_state[0]["Q"].double().clone()
    _feed(m, o, half, 2, 2)
    assert bool((st["oion"] == 1).all())
    Zt = _block(2, half) * ((q + 1e-4 * q.max()) / (1 - CB)).rsqrt()
    rho = 1 - CB
    lam, W = torch.linalg.eigh(CB * torch.eye(D, dtype=torch.float64) + rho * Zt.T @ Zt)
    U = st["oiU"][0].double()
    torch.testing.assert_close(st["oiK"][0].double(), lam[-K:].flip(0), rtol=1e-4, atol=0)
    assert (U.T @ U - torch.eye(K, dtype=torch.float64)).abs().max() < 1e-5
    torch.testing.assert_close((U * W[:, -K:].flip(1)).sum(0).abs(), torch.ones(K, dtype=torch.float64), atol=1e-4, rtol=0)
    assert st["oil"][0].item() == pytest.approx(lam[:-K].mean().item(), rel=1e-5)
    _feed(m, o, half, 3, 300)
    for side in ("A", "B"):
        s = o._lr_store[((D, D), side)]
        assert int(s["nref"][0]) == 0 and float(o._ny_get(s).abs().max()) == 0.0     # no refresh, no sketch update
        assert bool((s["oion"] == 1).all())


def test_first_start_rank_deficient_block_takes_a_random_orthonormal_completion():
    o = _one(lowrank_track_start="first")[1]
    torch.manual_seed(3)
    Zt = torch.randn(2, 4, D)                                                # rank 4 < k = 6
    U, Kt, l = o._oi_first_state(Zt, K, CB)
    assert (U.mT @ U - torch.eye(K)).abs().max() < 1e-5
    rho = 1 - CB
    sv = torch.linalg.svdvals(Zt.double())
    torch.testing.assert_close(Kt[:, :4].double(), CB + rho * sv ** 2, rtol=1e-4, atol=0)
    assert (Kt[:, 4:] - CB).abs().max() < 1e-5                               # tied with the complement at β
    torch.testing.assert_close(l.double(), torch.full((2,), CB, dtype=torch.float64), rtol=1e-5, atol=0)
    U2, K2, l2 = o._oi_first_state(Zt, K, CB)
    assert torch.equal(U, U2) and torch.equal(Kt, K2) and torch.equal(l, l2)


def test_first_start_stationary_stream_converges_to_the_top_k():
    T, half = _spiked()
    m, o = _one(lowrank_track_start="first")
    _feed(m, o, half, 1, 900)
    dg = T.diagonal()
    Dp = dg / dg.max() + 1e-4
    C = (T / dg.max()) / (Dp.sqrt()[:, None] * Dp.sqrt()[None, :])
    lam, V = torch.linalg.eigh(C)
    for side in ("A", "B"):
        st = o._lr_store[((D, D), side)]
        U = st["oiU"][0].double()
        assert ((V[:, -K:].T @ U) ** 2).sum().item() / K > 0.985
        Kq = ((C @ U) * U).sum(0)
        torch.testing.assert_close(st["oiK"][0].double(), Kq, rtol=0.15, atol=0)
        assert st["oil"][0].item() == pytest.approx(((C.diagonal().sum() - Kq.sum()) / (D - K)).item(), rel=0.05)


# ── logging, determinism, checkpoints, flags ────────────────────────────────────────────────────────────────────────
def test_logging_changes_nothing_and_reports_the_held_out_scale_and_the_scan(capsys):
    T, half = _spiked()
    (m0, o0), (m1, o1) = _one(), _one(lowrank_track_log_every=50)
    _feed(m0, o0, half, 1, 400); _feed(m1, o1, half, 1, 400)
    assert _same_params(m0, m1)
    t0, t1 = _state_tensors(o0), _state_tensors(o1)
    assert t0.keys() == t1.keys() and all(torch.equal(t0[x], t1[x]) for x in t0)
    ev = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith('{"') and '"track_oi"' in x]
    assert [e["step"] for e in ev] == list(range(50, 401, 50))
    assert ev[0]["oi_on"][_nm(o1, "A")] == 0.0 and "heldout_scale" not in ev[0]
    last = ev[-1]
    for side in ("A", "B"):
        nm = _nm(o1, side)
        assert last["n_updates"][nm] == 50.0 and last["heldout_scale"][nm] == pytest.approx(1.0, abs=0.1)
        assert last["level"][nm] == o1._lr_store[((D, D), side)]["oil"][0].item()
        assert 0 <= last["scan_swaps"][nm] <= K and 0 <= last["scan_nbot"][nm] <= K
        assert last["n_below_level"][nm] == 0.0
    assert "heldout_scale_med_d64" in last and any(x.startswith("level_med_") and x.endswith(".A") for x in last)


def test_scan_counts_complement_directions_that_outweigh_retained_ones():
    """`_oi_scan` on a constructed block: one complement direction far above every retained weight is one swap."""
    o = _one()[1]
    torch.manual_seed(0)
    Q = torch.linalg.qr(torch.randn(D, D)).Q
    U = Q[:, :K].unsqueeze(0)
    Kn, l = torch.tensor([[9.0, 8.0, 7.0, 6.0, 5.0, 1.02]]), torch.tensor([1.0])
    for amp, want in ((0.0, 0.0), (60.0, 1.0)):
        Zt = (amp * Q[:, K] + 0.0 * Q[:, 0]).view(1, 1, D).repeat(1, R, 1) / R ** 0.5       # tr(P Z̃ᵀZ̃ P) = amp²
        swaps, nbot = o._oi_scan(Zt, Zt @ U, l, Kn, l, CB)
        assert swaps.item() == want and nbot.item() == 0.0


@pytest.mark.parametrize("kw", [dict(lowrank_track_diag=True, lowrank_track_log_every=10),
                                dict(lowrank_track_start="first", lowrank_track_log_every=10),
                                dict(lowrank_track_diag=True, lowrank_track_start="first")])
def test_options_are_deterministic_with_expected_shapes_and_views(kw):
    runs = []
    for _ in range(2):
        m, o = _oi(state="compact", ny="resid8", lowrank_sketch_stride=2, **kw)
        _run(m, o, 1, 90)
        runs.append((m, o))
    (ma, oa), (mb, ob) = runs
    assert _same_params(ma, mb)
    ta, tb = _state_tensors(oa), _state_tensors(ob)
    assert ta.keys() == tb.keys() and all(torch.equal(ta[x], tb[x]) for x in ta)
    for idxs, gkey, side, dkey, st, j, i in _members(oa):
        assert bool((st["oion"] == 1).all()) and bool((st["oil"] > 0).all()) and bool((st["oiK"] > 0).all())
        assert st["oiU"].dtype == st["oiK"].dtype == st["oil"].dtype == torch.float32
        assert (st["oiU"].mT @ st["oiU"] - torch.eye(st["oiK"].shape[1])).abs().max() < 1e-5
        if kw.get("lowrank_track_diag"):
            assert tuple(st["oiD"].shape) == (len(idxs), st["oiU"].shape[1]) and st["oiD"].dtype == torch.float32
            assert bool((st["oiD"] > 0).all())
            assert oa.pair_state[i][f"lroiD_{side}"].data_ptr() == st["oiD"][j].data_ptr()
        else:
            assert "oiD" not in st and f"lroiD_{side}" not in oa.pair_state[i]
    assert all(bool(torch.isfinite(p).all()) for p in ma.parameters())


@pytest.mark.parametrize("kw", [dict(lowrank_track_diag=True), dict(lowrank_track_start="first"),
                                dict(lowrank_track_diag=True, lowrank_track_start="first")])
def test_options_checkpoint_round_trip(tmp_path, kw):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper
    base = dict(state="compact", ny="resid8")
    src_model = _PeftLikeWrapper(Tiny())
    _, src = _oi(model=src_model.inner, **base, **kw)
    _run(src_model.inner, src, 1, 75)
    ckpt = ckpt_dir_for_step(tmp_path / "oi", step=75)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=75, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    dst_model = _PeftLikeWrapper(Tiny())
    _, dst = _oi(model=dst_model.inner, **base, **kw)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    _equal_state(src, dst)
    for key, st in dst._lr_store.items():
        for x in LR.OI_STATE + (("oiD",) if kw.get("lowrank_track_diag") else ()):
            assert torch.equal(st[x], src._lr_store[key][x]), x
    _run(dst_model.inner, dst, 76, 140); _run(src_model.inner, src, 76, 140)
    assert _same_params(src_model.inner, dst_model.inner)
    if kw.get("lowrank_track_diag"):        # the diagonal's state does not load into a run without the option
        off_model = _PeftLikeWrapper(Tiny())
        _, off = _oi(model=off_model.inner, **base)
        with pytest.raises(ValueError, match="lowrank_track_diag"):
            load_checkpoint(ckpt, bare_model=off_model, optimizer=off, scheduler=None)


def test_flags_off_are_bitwise_the_tracker_and_before_the_hand_over_the_diag_option_is_polon():
    T, half = _spiked(seed=1)
    (m0, o0), (m1, o1) = _one(track="off"), _one(lowrank_track_diag=True)
    _feed(m0, o0, half, 1, 65); _feed(m1, o1, half, 1, 65)        # the diagonal is set by the block of step 65,
    assert _same_params(m0, m1)                                    # and applied from step 66
    _feed(m0, o0, half, 66, 80); _feed(m1, o1, half, 66, 80)
    assert not _same_params(m0, m1)
    (ma, oa), (mb, ob) = _one(), _one(lowrank_track_diag=False, lowrank_track_start="sketch", lowrank_track_log_every=0,
                                      lowrank_level_scale=1.0)
    _feed(ma, oa, half, 1, 90); _feed(mb, ob, half, 1, 90)
    assert _same_params(ma, mb)
    ta, tb = _state_tensors(oa), _state_tensors(ob)
    assert ta.keys() == tb.keys() and all(torch.equal(ta[x], tb[x]) for x in ta)
    assert not any("oiD" in x for x in ta)


@pytest.mark.parametrize("kw,match", [
    (dict(lowrank_track="off", lowrank_track_diag=True), "require lowrank_track='oi'"),
    (dict(lowrank_track="off", lowrank_track_start="first"), "require lowrank_track='oi'"),
    (dict(lowrank_track="off", lowrank_track_log_every=5), "require lowrank_track='oi'"),
    (dict(lowrank_track_start="64"), "lowrank_track_start must be"),
    (dict(lowrank_track="off", lowrank_level_scale=0.5), "lowrank_level_scale != 1 requires"),
    (dict(lowrank_track="off", lowrank_level_fit=True, lowrank_level_scale=0.5), "lowrank_level_scale != 1 requires"),
])
def test_options_refuse_unsupported_configurations(kw, match):
    with pytest.raises(ValueError, match=match):
        _oi(**kw)


def test_cli_flags_round_trip():
    from lora_playground.optim import build_optimizer
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    P = make_parser()
    a = P.parse_args([])
    assert (a.lowrank_track_diag, a.lowrank_track_start, a.lowrank_track_log_every, a.lowrank_level_scale) == (
        False, "sketch", 0, 1.0)
    a = P.parse_args(["--lowrank_track_diag", "--lowrank_track_start", "first", "--lowrank_track_log_every", "100",
                      "--lowrank_level_scale", "0.5"])
    assert (a.lowrank_track_diag, a.lowrank_track_start, a.lowrank_track_log_every, a.lowrank_level_scale) == (
        True, "first", 100, 0.5)
    assert P.parse_args(["--no-lowrank_track_diag"]).lowrank_track_diag is False
    assert {"lowrank_track_diag", "lowrank_track_start", "lowrank_track_log_every", "lowrank_level_scale"} <= CONFIG_FIELDS

    def build(**kw):
        torch.manual_seed(0)
        return build_optimizer(Tiny(), optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", lowrank_rank=6, lowrank_oversample=8,
                               lowrank_probe="rademacher", polar_method="polar_express", muon_ns_steps=8,
                               cw_merged_fro=True, **kw)
    o = build(lowrank_track="oi", lowrank_track_diag=True, lowrank_track_start="first", lowrank_track_log_every=7)
    assert (o.lowrank_track_diag, o.lowrank_track_start, o.lowrank_track_log_every) == (True, "first", 7)
    o = build()
    assert (o.lowrank_track_diag, o.lowrank_track_start, o.lowrank_track_log_every, o.lowrank_level_scale) == (
        False, "sketch", 0, 1.0)
    assert build(lowrank_level_fit=True, lowrank_level_rule="kl", lowrank_level_scale=2.0).lowrank_level_scale == 2.0


# ── lowrank_level_scale (diagnostic) ────────────────────────────────────────────────────────────────────────────────
def test_level_scale_multiplies_the_deployed_kl_level_only():
    def run(c):
        m, o = _opt(dense=False, cw_merged_fro=True, lowrank_level_fit=True, lowrank_level_rule="kl",
                    lowrank_refresh_every=8, lowrank_level_scale=c)
        _run(m, o, 1, 8)
        return m, o
    (m1, o1), (m2, o2) = run(1.0), run(0.5)
    assert _same_params(m1, m2)                                      # the refresh at step 8 runs after the update
    for key, s1 in o1._lr_store.items():
        s2 = o2._lr_store[key]
        assert torch.equal(s1["K"], s2["K"]) and torch.equal(o1._U(s1), o2._U(s2))
        torch.testing.assert_close(s2["lvl"], 0.5 * s1["lvl"], rtol=1e-6, atol=0)
        assert bool((s1["lvl"] != 1).any())
