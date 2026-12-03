"""damped_placement="raw" on the lowrank_track="oi" tracker (the cand rule: polon's diagonal, start "first", floor,
rebase): Y_θ = (T̂ + θ̃ I)^-1 with T̂ = D^1/2 R̂ D^1/2, R̂ = I + U (λ - 1) Uᵀ, λ = oiK / oil (LowRankCurvatureWhitenLoRA
`_dmp_sync_oi`, lora_playground/optim.py). CPU, tiny tensors; float64 only as reference."""
import math

import pytest
import torch

from lora_playground.optim import EULER_GAMMA, LowRankCurvatureWhitenLoRA as LR, damping_theta
from tests.test_lowrank_refresh_cholqr import PROD
from tests.test_track_oi import D, K, R, _One, _spiked

CAND = dict(lowrank_track="oi", lowrank_track_start="first", lowrank_track_floor=True, lowrank_track_rebase=True)


def _cand(refresh_every=1000, warmup=True, **kw):
    torch.manual_seed(0)
    m = _One()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.3)
    o = LR(m, lr=1e-3, **PROD, lowrank_rank=K, lowrank_oversample=8, lowrank_probe="rademacher",
           precond="one-sided", lowrank_refresh_every=refresh_every, lowrank_refresh_warmup=warmup,
           lowrank_state="fp32", cw_merged_fro=True, **{**CAND, **kw})
    if o._dmp_on:
        o.damped_lr_sum = 1e-3 * 100
    return m, o


def _feed(m, o, half, t0, t1, toks=None):
    for t in range(t0, t1 + 1):
        g = torch.Generator().manual_seed(1000 + t)
        m.l1.lora_A["default"].weight.grad = torch.randn(R, D, generator=g) @ half
        m.l1.lora_B["default"].weight.grad = (torch.randn(R, D, generator=g) @ half).T.contiguous()
        if o._dmp_on:
            o.damped_observe_tokens(64.0 if toks is None else toks[t - t0])
        o.step()


def _factor(o, side):
    """The step's d-side factor S on pair 0 (S = D_eff^-1/2 (I + V C Vᵀ)), from the step's own apply functions, fp64."""
    x = o.pair_state[0]["Q" if side == "A" else "P"].unsqueeze(0)
    Dm = o._rdinv_side([0], side, x)[0].double()
    o._lr_cache = {}
    lr = o._lowrank_group([0])
    o._lr_cache = {}
    N = o._lowrank_isqrt(lr, side, torch.eye(D).unsqueeze(0))[0].double()
    return Dm[:, None] * N if side == "A" else (N * Dm[None, :]).T


def _cand_metric(o, side):
    """Dense fp64 T̂ = D^1/2 (I + U (λ - 1) Uᵀ) D^1/2 from the stored tracker state and polon's D (the next step's)."""
    st = o._lr_store[((D, D), side)]
    U = o._oi_U(st)[0].double()
    lam = (st["oiK"][0] / st["oil"][0]).double()
    Dd = o._rdinv(o.pair_state[0]["Q" if side == "A" else "P"].float()).double().square().reciprocal()
    Rh = torch.eye(D, dtype=torch.float64) + (U * (lam - 1)) @ U.T
    return Dd.sqrt()[:, None] * Rh * Dd.sqrt()[None, :]


def _whiten_err(S, M):
    E = S.T @ M @ S
    return torch.linalg.matrix_norm(E - torch.eye(len(E), dtype=E.dtype), 2).item()


def test_theta_zero_is_cand_bitwise_and_tiny_theta_is_cand_to_fp32():
    """θ̃ = 0 (fixed): no store is damped, the run is the undamped cand bitwise. θ̃ = 1e-12: the damped factor path
    runs on every step and reproduces cand to fp32 accuracy."""
    _, half = _spiked()
    m0, o0 = _cand()
    _feed(m0, o0, half, 1, 12)
    m1, o1 = _cand(damped_placement="raw", damped_theta_rule="fixed", damped_theta_value=0.0)
    _feed(m1, o1, half, 1, 12)
    assert not any(o1._dmp_active.values())
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)
    m2, o2 = _cand(damped_placement="raw", damped_theta_rule="fixed", damped_theta_value=1e-12)
    _feed(m2, o2, half, 1, 12)
    assert all(o2._dmp_active.values()) and len(o2._dmp_active) == 2
    for a, b in zip(m0.parameters(), m2.parameters()):
        torch.testing.assert_close(b, a, rtol=0, atol=2e-6)
    for side in ("A", "B"):     # and the tracked state it is built from is untouched by the deployed metric's path
        for x in ("oiU", "oiK", "oil"):
            torch.testing.assert_close(o2._lr_store[((D, D), side)][x], o0._lr_store[((D, D), side)][x],
                                       rtol=0, atol=1e-5)


# fp32 accuracy of cand's OWN (undamped) factor on this stream, ‖SᵀT̂S - I‖₂: 4.6e-7 (A) / 1.1e-6 (B), the ratio-0
# case below; the damped factor measured 3e-7 to 1e-6 at θ̃/δ in {1, 120, 1e4}. The same S against T̂ without θ̃ errs by
# >= 3.3e-3, and against T̂ at level 1 (K in place of K / ℓ) by >= 0.2, so the bound separates both mistakes.
WHITEN_TOL = 1e-5


@pytest.mark.parametrize("side", ["A", "B"])
@pytest.mark.parametrize("ratio", [0.0, 1.0, 120.0, 1e4])
def test_damped_factor_is_the_dense_inverse_of_cand_plus_theta(side, ratio):
    """S Sᵀ = (D^1/2 R̂ D^1/2 + θ̃ I)^-1 against a dense fp64 reference from the stored U, oiK, oil and D (D_t = D_r:
    the factor is re-formed after every step from the D the next step reads). ratio 0: cand's own factor."""
    _, half = _spiked()
    th = ratio * 1e-4
    kw = dict(damped_placement="raw", damped_theta_rule="fixed", damped_theta_value=th) if ratio else {}
    m, o = _cand(**kw)
    _feed(m, o, half, 1, 70)
    st = o._lr_store[((D, D), side)]
    l = st["oil"][0].item()
    assert l != pytest.approx(1.0, rel=1e-3)                   # a level away from polon's, so λ = K / ℓ matters
    if ratio:
        assert abs(st["Xth"][0].item() / th - 1) < 1e-6 and o._dmp_active[id(st)]
    ref = _cand_metric(o, side) + th * torch.eye(D, dtype=torch.float64)
    assert _whiten_err(_factor(o, side), ref) < WHITEN_TOL


def test_theta_is_held_between_refreshes_and_the_factor_follows_the_tracker():
    """θ̃ is formed on polon's refresh schedule (refresh every 5 here) and held; the factor moves with the tracker on
    every step; Xn counts the member's θ̃ updates."""
    _, half = _spiked()
    m, o = _cand(refresh_every=5, warmup=False, damped_placement="raw", damped_theta_rule="spectral", damped_G=0.5)
    _feed(m, o, half, 1, 5)
    st = o._lr_store[((D, D), "A")]
    assert int(st["Xn"][0]) == 1 and o._dmp_active[id(st)]
    th5, C5 = st["Xth"].clone(), st["XC"].clone()
    _feed(m, o, half, 6, 7)
    assert torch.equal(st["Xth"], th5) and not torch.equal(st["XC"], C5)
    ref = _cand_metric(o, "A") + th5[0].double() * torch.eye(D, dtype=torch.float64)
    assert _whiten_err(_factor(o, "A"), ref) < WHITEN_TOL
    _feed(m, o, half, 8, 10)
    assert int(st["Xn"][0]) == 2 and not torch.equal(st["Xth"], th5)


@pytest.mark.parametrize("rule", ["boundary", "spectral", "fixed"])
def test_damping_theta_level_divides_the_raw_units(rule):
    """With side_stats["level"] = ℓ every rule's θ̃ is θ₀ / (ℓ·Tmax) (fixed: θ₀ = θ̃ ℓ Tmax); ℓ = 1 is the default."""
    st = {"trT": torch.tensor([3.7e-3, 2.0e-3]), "Tmax": torch.tensor([2.1e-5, 4.0e-5]), "d": 64, "r": 16,
          "rho": torch.tensor([0.6, 0.3])}
    kw = {"boundary": {}, "spectral": dict(G=0.3), "fixed": dict(value=2e-3)}[rule]
    th1, t01 = damping_theta(dict(st), 0.1, {"lr_sum": 0.5}, 64.0, rule=rule, nu=0.07, **kw)
    lev = torch.tensor([0.37, 2.5])
    thl, t0l = damping_theta({**st, "level": lev}, 0.1, {"lr_sum": 0.5}, 64.0, rule=rule, nu=0.07, **kw)
    torch.testing.assert_close(thl, t0l / (lev * st["Tmax"]), rtol=1e-6, atol=0)
    if rule == "fixed":
        torch.testing.assert_close(thl, th1, rtol=0, atol=0)
    else:
        torch.testing.assert_close(t0l, t01, rtol=0, atol=0)
        torch.testing.assert_close(thl, th1 / lev, rtol=1e-6, atol=0)


def test_boundary_on_the_tracker_is_theta0_over_level_times_Tmax():
    """At a real refresh of the cand tracker: θ₀ is the boundary formula on polon's tr T (raw units, as without the
    tracker), and θ̃ = θ₀ / (ℓ·Tmax) per side with ℓ = oil at the refresh and Tmax = r max q / (1 - cb^t)."""
    _, half = _spiked()
    m, o = _cand(refresh_every=5, warmup=False, damped_placement="raw")
    toks = [50.0, 70.0, 64.0, 60.0, 66.0]
    s_hist = []
    orig = o._dmp_accum

    def spy(idxs, s_m, lr):
        s_hist.append((s_m.clone(), float(lr)))
        return orig(idxs, s_m, lr)
    o._dmp_accum = spy
    _feed(m, o, half, 1, 5, toks)
    rec = o.damped_pop_log()
    assert len(rec) == 1 and rec[0]["step"] == 5
    cb, t = o.curvature_beta, 5
    n_tok = sum(toks) / len(toks)
    rho = sum(sm[0].item() for sm, _ in s_hist) / sum(lr for _, lr in s_hist)
    for side, key in (("A", "Q"), ("B", "P")):
        st = o._lr_store[((D, D), side)]
        q = o.pair_state[0][key].double()
        init = float(o._metric_init_eps) * cb ** t
        trT = R * (q - init).clamp_min(0).sum().item() / (1 - cb ** t)
        Tmax = R * q.max().item() / (1 - cb ** t)
        th0 = (R / n_tok) * math.sqrt(o._dmp_nu * trT / (math.log(D) + EULER_GAMMA)) / (rho * o.damped_lr_sum)
        x = [y for y in rec[0]["sides"] if y["side"] == side][0]
        l = st["oil"][0].item()
        assert x["level"] == pytest.approx(l, rel=1e-6) and l != pytest.approx(1.0, rel=1e-3)
        assert x["theta0"] == pytest.approx(th0, rel=1e-4)
        assert x["theta"] == pytest.approx(th0 / (l * Tmax), rel=1e-4)
        assert st["Xth"][0].item() == pytest.approx(x["theta"], rel=1e-6)


def test_checkpoint_round_trip_continues_bitwise():
    _, half = _spiked()
    kw = dict(damped_placement="raw", damped_theta_rule="fixed", damped_theta_value=1e-2)
    m, o = _cand(**kw)
    _feed(m, o, half, 1, 6)
    snap_p = [p.detach().clone() for p in m.parameters()]
    snap_s = {i: {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()} for i, st in o.pair_state.items()}
    _feed(m, o, half, 7, 9)
    ref = [p.detach().clone() for p in m.parameters()]
    m2, o2 = _cand(**kw)
    with torch.no_grad():
        for p, q in zip(m2.parameters(), snap_p):
            p.copy_(q)
    for i, st in snap_s.items():
        for k, v in st.items():
            if torch.is_tensor(o2.pair_state[i].get(k)):
                o2.pair_state[i][k].copy_(v)
            else:
                o2.pair_state[i][k] = v
    o2._dmp_tok = [o._dmp_tok[0] - 3 * 64.0, o._dmp_tok[1] - 3]
    o2.after_checkpoint_load()
    _feed(m2, o2, half, 7, 9)
    for a, b in zip(m2.parameters(), ref):
        assert torch.equal(a, b)


def test_guards():
    with pytest.raises(ValueError, match="only with damped_placement='raw'"):
        _cand(damped_placement="whitened")
    with pytest.raises(ValueError, match="lowrank_track_level_one off"):
        _cand(damped_placement="raw", lowrank_track_level_one=True)
    with pytest.raises(ValueError, match="lowrank_track_diag off"):
        _cand(damped_placement="raw", lowrank_track_rebase=False, lowrank_track_diag=True)
