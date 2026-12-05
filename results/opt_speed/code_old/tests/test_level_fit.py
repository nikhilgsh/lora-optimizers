"""lowrank_level_fit / lowrank_select: the complement's level of LowRankCurvatureWhitenLoRA's metric fitted from
consecutive sketch updates, w0 = (a - e) / b, deployed as K / level. CPU, tiny tensors; float64 only as reference."""
import json

import pytest
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from lora_playground.warm_sketch import refresh
from tests.test_dense_ref import _force, _hadamard, _members, _opt, _run
from tests.test_lowrank_refresh_cholqr import PROD, Lora, Tiny
from tests.test_lowrank_sketch_stride import _state_tensors


def _lv(**kw):
    return _opt(dense=False, lowrank_level_fit=True, cw_merged_fro=True, **kw)


class _One(nn.Module):
    def __init__(self, d=64, r=8):
        super().__init__()
        self.l1 = Lora(d, d, r)


def _one(k, **kw):
    torch.manual_seed(0)
    m = _One()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    return m, LR(m, lr=1e-3, **PROD, lowrank_rank=k, lowrank_oversample=8, lowrank_probe="rademacher",
                 precond="one-sided", lowrank_refresh_every=10 ** 9, lowrank_state="fp32", lowrank_level_fit=True,
                 cw_merged_fro=True, **kw)


ROT = 0.03      # rotation of the test bases off the eigenvectors (at 0.15 the cone's exact κ is negative: fallback)


def _population(d, k, c, seed=0):
    """M = c P + U diag(λ) Uᵀ with unit diagonal (Hadamard columns): the complement of U sits at level c."""
    U = _hadamard(d)[:, 1:1 + k]
    g = torch.Generator().manual_seed(seed)
    lam = 0.5 + torch.rand(k, generator=g, dtype=torch.float64)
    lam = lam * d * (1 - c * (1 - k / d)) / lam.sum()
    M = c * (torch.eye(d, dtype=torch.float64) - U @ U.T) + (U * lam) @ U.T
    torch.testing.assert_close(M.diagonal(), torch.ones(d, dtype=torch.float64))
    return M, U, lam


def _setup(k, U, K, eps=None, s0=1.0):
    """A one-side optimizer whose store holds the basis U, the weights K and an open interval with whitening 1,
    damping ε and EMA weight s0 (so the target is C = s0 M + diag(ε) for rows with E[ZᵀZ] = M)."""
    d = U.shape[0]
    m, o = _one(k)
    st = o._lr_store[((d, d), "A")]
    o._set_U(st, [0], U.float().unsqueeze(0))
    st["K"][0].copy_(K)
    st["lfw"].fill_(1.0)
    st["lfev"][0].copy_(torch.zeros(d) if eps is None else eps)
    st["lfs0"].fill_(s0)
    o._lvl_frame(st)
    return o, st


def _feed(o, st, M, n_updates, r=8, cb=0.98, seed=1):
    g = torch.Generator().manual_seed(seed)
    e, V = torch.linalg.eigh(M)
    half = ((V * e.clamp_min(0).sqrt()) @ V.T).float()
    for _ in range(n_updates):
        Z = (torch.randn(1, r, M.shape[0], generator=g) @ half) / r ** 0.5       # E[ZᵀZ] = M
        o._lvl_observe(st, Z, o._U(st), cb)


def _exact(C, U, K):
    """The five traces and the cone's coefficients on the exact target C (float64)."""
    d = C.shape[0]
    P = torch.eye(d, dtype=torch.float64) - U @ U.T
    S = U.T @ C @ U
    a, f = (P @ C).diagonal().sum(), (S.diagonal() / K).sum()
    b = ((P @ C @ P) ** 2).sum()
    e = ((U.T @ C @ P @ C @ U).diagonal() / K).sum()
    g = ((S / K[:, None]) * (S / K[:, None]).T).sum()
    det = b * g - e * e
    return dict(a=a, f=f, b=b, e=e, g=g, w=(a * g - e * f) / det, kappa=(b * f - e * a) / det)


def _J(C, Y):
    YC = Y @ C
    return (1 - YC.diagonal().sum() / (C.shape[0] * (YC * YC.T).sum()).sqrt()).item()


def _y(U, K, level):
    """The deployed inverse up to scale: P + level U K^-1 Uᵀ (K <- K / level)."""
    return torch.eye(U.shape[0], dtype=torch.float64) - U @ U.T + level * (U / K) @ U.T


def test_exact_normal_equations_are_metric_conditions_level_family():
    """The five traces and the 2 x 2 solve against lora_playground.metric_conditions (`exact_frame`, `solve_atoms`
    on `nested_families(K)["level"]`): Y = w0 I + U diag(wv) Uᵀ with w0 = w, wv = κ / K - w."""
    from lora_playground.metric_conditions import exact_frame, nested_families, solve_atoms
    d, k = 64, 6
    M, U0, lam0 = _population(d, k, 0.5)
    g = torch.Generator().manual_seed(5)
    U = torch.linalg.qr(U0 + ROT * torch.randn(d, k, generator=g, dtype=torch.float64)).Q
    K = 1.7 * (U.T @ M @ U).diagonal()
    C = 0.8 * M + torch.diag(0.02 + 0.1 * torch.rand(d, generator=g, dtype=torch.float64))
    x = _exact(C, U, K)
    w0, wv = solve_atoms(exact_frame(C, U), nested_families(K)["level"])
    assert w0.item() == pytest.approx(x["w"].item(), rel=1e-9)
    torch.testing.assert_close((wv + w0) * K, torch.full_like(K, x["kappa"].item()), rtol=1e-8, atol=0)
    # and the cone's optimum is the J-optimum over the level
    best = _J(C, _y(U, K, (x["kappa"] / x["w"]).item()))
    for fct in (0.7, 0.9, 1.1, 1.4):
        assert best <= _J(C, _y(U, K, fct * (x["kappa"] / x["w"]).item())) + 1e-12


def test_accumulators_estimate_the_five_statistics_of_the_damped_target():
    """Rotated basis, K off its Ritz values, damping ε and s0 < 1: a, f, b, e, g from 600 updates (consecutive pairs)
    against the exact traces of C = s0 M + diag(ε), and the fitted coefficients against the exact solve."""
    d, k, s0 = 64, 6, 0.8
    M, U0, lam0 = _population(d, k, 0.5)
    g = torch.Generator().manual_seed(5)
    U = torch.linalg.qr(U0 + ROT * torch.randn(d, k, generator=g, dtype=torch.float64)).Q
    K = 1.7 * (U.T @ M @ U).diagonal()
    eps = 0.02 + 0.1 * torch.rand(d, generator=g, dtype=torch.float64)
    o, st = _setup(k, U, K, eps.float(), s0)
    _feed(o, st, M, 600)
    Uq = o._U(st)[0].double()
    x = _exact(s0 * M + torch.diag(eps), Uq, K)
    fit = LR._lvl_fit(st)
    assert bool(fit["ok"][0]) and int(st["lfnp"][0]) == 599
    for key, tol in (("a", 0.03), ("f", 0.05), ("b", 0.08), ("g", 0.12)):
        assert fit[key][0].item() == pytest.approx(x[key].item(), rel=tol), key
    assert fit["e"][0].item() == pytest.approx(x["e"].item(), rel=0.2, abs=0.01 * x["a"].item())
    assert fit["level"][0].item() == pytest.approx((x["kappa"] / x["w"]).item(), rel=0.2)
    # the damping terms matter here: without them the statistics are visibly off
    assert abs(s0 * st["lfa"][0].item() / st["lfs1"][0].item() - x["a"].item()) > 0.05 * x["a"].item()


@pytest.mark.parametrize("c,k", [(0.5, 6), (2.0, 40)])
def test_level_with_exact_eigenvectors_is_s2_over_s1_of_the_leftover(c, k):
    d = 64
    M, U, lam = _population(d, k, c)
    o, st = _setup(k, U, lam)
    _feed(o, st, M, 400)
    fit = LR._lvl_fit(st)
    assert bool(fit["ok"][0]) and int(st["lfnp"][0]) == 399
    assert abs(fit["e"][0].item()) < 0.05 * fit["a"][0].item()        # exact eigenvectors: no leakage term
    assert fit["level"][0].item() == pytest.approx(c, rel=0.1)       # S2 / S1 of the leftover = its level
    assert LR._lvl_fit(st, "ls")["level"][0].item() == pytest.approx(c, rel=0.1)       # the two rules coincide here


@pytest.mark.parametrize("kscale", [0.4, 3.0])
def test_cone_recovers_the_j_optimal_level_when_k_is_mis_scaled_and_the_frozen_k_fit_does_not(kscale):
    """Invariant basis, K = κ0 Λ: the J-optimal level is (S2 / S1) κ0 ... i.e. the complement's true level 0.5 in the
    units of the mis-scaled K. The cone's ratio follows κ0; (a - e) / b stays at 0.5 and is worse on J."""
    d, k, c = 64, 6, 0.5
    M, U, lam = _population(d, k, c)
    K = kscale * lam
    o, st = _setup(k, U, K)
    _feed(o, st, M, 500)
    cone, ls = LR._lvl_fit(st)["level"][0].item(), LR._lvl_fit(st, "ls")["level"][0].item()
    Uq = o._U(st)[0].double()
    assert cone == pytest.approx(c * kscale, rel=0.1)                 # P / c + U Λ^-1 Uᵀ ∝ P + (c κ0) U K^-1 Uᵀ
    assert ls == pytest.approx(c, rel=0.1)                            # does not see the scale of K
    grid = [c * kscale * fct for fct in (0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0)]
    best = min(grid, key=lambda lv: _J(M, _y(Uq, K, lv)))
    assert best == c * kscale                                         # the hindsight-best level on the grid
    assert _J(M, _y(Uq, K, cone)) < _J(M, _y(Uq, K, ls)) - 1e-3
    assert _J(M, _y(Uq, K, cone)) < _J(M, _y(Uq, K, 1.0)) - 1e-3


@pytest.mark.parametrize("c,k", [(0.5, 6), (2.0, 40)])
def test_level_on_an_inexact_basis_improves_the_exact_j_over_level_1(c, k):
    d = 64
    M, U0, lam0 = _population(d, k, c)
    g = torch.Generator().manual_seed(5)
    U = torch.linalg.qr(U0 + ROT * torch.randn(d, k, generator=g, dtype=torch.float64)).Q           # rotated basis
    K = (U.T @ M @ U).diagonal().clone()                                                            # its Ritz values
    o, st = _setup(k, U, K)
    _feed(o, st, M, 600)
    Uq = o._U(st)[0].double()
    x = _exact(M, Uq, K)
    fit = LR._lvl_fit(st)
    lx = (x["kappa"] / x["w"]).item()
    assert bool(fit["ok"][0]) and fit["level"][0].item() == pytest.approx(lx, rel=0.15)
    assert _J(M, _y(Uq, K, fit["level"][0].item())) < _J(M, _y(Uq, K, 1.0)) - 1e-3
    for fct in (0.8, 0.95, 1.05, 1.25):
        assert _J(M, _y(Uq, K, lx)) <= _J(M, _y(Uq, K, fct * lx)) + 1e-12


def test_level_falls_back_when_the_cone_solution_leaves_the_positive_quadrant():
    """A strongly rotated basis: the exact 2 x 2 solution has κ < 0 (the leakage term e dominates), the estimate
    agrees, and the rule deploys polon's level."""
    d, k = 64, 6
    M, U0, lam0 = _population(d, k, 0.5)
    g = torch.Generator().manual_seed(5)
    U = torch.linalg.qr(U0 + 0.15 * torch.randn(d, k, generator=g, dtype=torch.float64)).Q
    K = (U.T @ M @ U).diagonal().clone()
    o, st = _setup(k, U, K)
    _feed(o, st, M, 600)
    x = _exact(M, o._U(st)[0].double(), K)
    fit = LR._lvl_fit(st)
    assert x["kappa"].item() < 0 and not bool(fit["ok"][0]) and fit["level"][0].item() == 1.0
    for key, tol in (("a", 0.03), ("f", 0.05), ("b", 0.08), ("e", 0.15), ("g", 0.12)):      # the statistics are fine
        assert fit[key][0].item() == pytest.approx(x[key].item(), rel=tol), key


def test_level_falls_back_to_one_without_two_pairs_or_with_a_non_positive_solution():
    d, k = 64, 6
    M, U, lam = _population(d, k, 0.5)
    o, st = _setup(k, U, lam)
    _feed(o, st, M, 2)                                                # one pair
    fit = LR._lvl_fit(st)
    assert not bool(fit["ok"][0]) and fit["level"][0].item() == 1.0 and fit["w"][0].item() == 1.0
    _feed(o, st, M, 50, seed=2)
    assert bool(LR._lvl_fit(st)["ok"][0])
    st["lfe"].fill_(1e9)                                              # b g - e² < 0
    fit = LR._lvl_fit(st)
    assert not bool(fit["ok"][0]) and fit["level"][0].item() == 1.0


def test_level_is_deployed_as_k_over_level_at_the_refresh_after_a_fitted_interval(capsys):
    m, o = _lv(lowrank_refresh_every=10, lowrank_forward_est=True)
    _run(m, o, 1, 10)
    for st in o._lr_store.values():      # first refresh: the closing interval's basis was the initial one -> level 1
        assert bool((st["lvl"] == 1).all()) and bool((st["nref"] == 1).all()) and bool((st["lfnp"] == 0).all())
    _run(m, o, 11, 19)
    assert all(bool((st["lfnp"] == 8).all()) and bool((st["lfs0"] > 0).all()) for st in o._lr_store.values())
    capsys.readouterr()
    _run(m, o, 20, 20)
    for idxs, gkey, side, dkey, st, j, i in _members(o):
        assert (st["lvl"] - 1).abs().min() > 1e-3 and bool((st["lfnp"] == 0).all())
        torch.testing.assert_close(st["lvl"], st["lvk"] / st["lvw"])
        assert o.pair_state[i][f"lrlvl_{side}"].data_ptr() == st["lvl"][j].data_ptr()
        grp = o._lowrank_group(list(idxs))
        torch.testing.assert_close(grp[side][1][j], st["K"][j] / st["lvl"][j] - 1.0)       # the step reads K / level
        o._lr_cache = {}
        D, U, K = o.applied_dside_factors(i, side)
        torch.testing.assert_close(K, st["K"][j] / st["lvl"][j])
    ev = [json.loads(l) for l in capsys.readouterr().out.splitlines() if '"forward_est"' in l]
    e20, e = ev[-1], None
    assert e20["step"] == 20 and all(v == 1.0 for v in e20["level"].values())      # deployed over (10, 20]: level 1
    lv = {f"{o._fwd_names[i]}.{side}": st["lvl"][j].item() for idxs, gkey, side, dkey, st, j, i in _members(o)}
    for name, v in e20["level_next"].items():
        assert v != 1.0 and e20["level_ok"][name] == 1.0 and e20["lvl_pairs"][name] == 9.0
        assert v == pytest.approx(lv[name], rel=1e-6) and "level_next_ls" in e20       # what the refresh deployed
        a, f, b, ee, g = (e20[f"lvl_{x}"][name] for x in ("a", "f", "b", "e", "g"))
        assert v == pytest.approx((b * f - ee * a) / (a * g - ee * f), rel=1e-3)        # κ / w of the 2 x 2 solve
        assert v == pytest.approx(e20["lvl_kappa_next"][name] / e20["lvl_w_next"][name], rel=1e-5)
        assert e20["level_next_ls"][name] == pytest.approx(b / (a - ee), rel=1e-3)
        assert e20["Jhat_deployed"][name] == pytest.approx(e20["Jhat_polon"][name], abs=1e-6)      # level 1 deployed
        assert e20["lvl_w"][name] == 1.0 and e20["lvl_kappa"][name] == 1.0
    assert {"level_next_med_d64", "lvl_a_med_l1.A", "lvl_g_med_l1.B", "Jhat_deployed_med_l2.B"} <= e20.keys()
    _run(m, o, 21, 30)
    e = [json.loads(l) for l in capsys.readouterr().out.splitlines() if '"forward_est"' in l][-1]
    for name in e["level"]:                                                          # now the fitted level was deployed
        assert e["level"][name] == pytest.approx(e20["level_next"][name], rel=1e-6)
        assert abs(e["Jhat_deployed"][name] - e["Jhat_polon"][name]) > 1e-6


def test_overall_scale_of_a_sides_metric_does_not_change_the_step():
    """Why the level is K <- K / level alone: scaling one side's whole metric (here its D^-1/2 by 3 and 1/5) leaves
    the one-sided step unchanged (msign and the merged Frobenius rule's per-factor normalization)."""
    (m0, o0), (m1, o1) = _opt(dense=False, cw_merged_fro=True), _opt(dense=False, cw_merged_fro=True)
    orig = o1._rdinv_side
    o1._rdinv_side = lambda idxs, side, x, partner_trace=None: orig(idxs, side, x, partner_trace) * (3.0 if side == "A" else 0.2)
    for o, m in ((o0, m0), (o1, m1)):
        _run(m, o, 1, 6); _force(o); _run(m, o, 7, 12)
    for a, b in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("state,ny", [("fp32", "dense"), ("compact", "resid8")])
def test_level_fit_off_is_bitwise_default(state, ny):
    kw = dict(state=state, ny=ny, dense=False)
    (m0, o0), (m1, o1) = _opt(**kw), _opt(lowrank_level_fit=False, lowrank_select="kl", **kw)
    for m, o in ((m0, o0), (m1, o1)):
        _run(m, o, 1, 6); _force(o); _run(m, o, 7, 10); _force(o); _run(m, o, 11, 12)
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)
    t0, t1 = _state_tensors(o0), _state_tensors(o1)
    assert t0.keys() == t1.keys()
    for key in t0:
        assert torch.equal(t0[key], t1[key]), key
    assert not any(k.startswith(tuple(f"lr{x}_" for x in LR.LVL_STATE)) for st in o1.pair_state.values() for k in st)
    assert not any(x in st for st in o1._lr_store.values() for x in LR.LVL_STATE + ("lfZ", "lfP", "lfh", "lfF"))


def test_level_fit_leaves_the_estimator_untouched():
    """The sketch, K, Dw and the diagonals are polon's own with the flag on (only the step reads the level)."""
    kw = dict(state="compact", ny="resid8", lowrank_refresh_every=6, lowrank_sketch_stride=2, dense=False,
              cw_merged_fro=True)
    (m0, o0), (m1, o1) = _opt(**kw), _opt(lowrank_level_fit=True, **kw)
    _run(m0, o0, 1, 26); _run(m1, o1, 1, 26)
    for key, st in o1._lr_store.items():
        for x in ("K", "Dw", "nref", "gstep", "Uq", "Nyq", "Nyc"):
            assert torch.equal(st[x], o0._lr_store[key][x]), x
        assert (st["lvl"] - 1).abs().max() > 1e-3
    for i in o0.pair_state:
        assert torch.equal(o0.pair_state[i]["Q"], o1.pair_state[i]["Q"])
    assert any(not torch.equal(a, b) for a, b in zip(m0.parameters(), m1.parameters()))     # the step did change


def test_level_fit_checkpoint_round_trip(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper
    kw = dict(state="compact", ny="resid8", lowrank_refresh_every=6)
    src_model = _PeftLikeWrapper(Tiny())
    _, src = _lv(model=src_model.inner, **kw)
    _run(src_model.inner, src, 1, 15)
    ckpt = ckpt_dir_for_step(tmp_path / "lv", step=15)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=15, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    dst_model = _PeftLikeWrapper(Tiny())
    _, dst = _lv(model=dst_model.inner, **kw)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    _equal_state(src, dst)
    for key, st in dst._lr_store.items():
        assert (st["lvl"] - 1).abs().max() > 1e-3 and bool((st["lfnp"] == 2).all()) and bool((st["lfh"] == 0).all())
    _run(dst_model.inner, dst, 16, 16); _run(src_model.inner, src, 16, 16)
    for a, b in zip(src_model.inner.parameters(), dst_model.inner.parameters()):
        assert torch.equal(a, b)                    # the deployed level was restored: the next step is the same
    _run(dst_model.inner, dst, 17, 24)
    assert all(bool(torch.isfinite(p).all()) for p in dst_model.inner.parameters())
    off_model = _PeftLikeWrapper(Tiny())
    _, off = _opt(dense=False, model=off_model.inner, cw_merged_fro=True, **kw)
    with pytest.raises(ValueError, match="lowrank_level_fit"):
        load_checkpoint(ckpt, bare_model=off_model, optimizer=off, scheduler=None)
    # a flag-off checkpoint resumes a flag-on run at level 1
    plain_model = _PeftLikeWrapper(Tiny())
    _, plain = _opt(dense=False, model=plain_model.inner, cw_merged_fro=True, **kw)
    _run(plain_model.inner, plain, 1, 15)
    ckpt0 = ckpt_dir_for_step(tmp_path / "plain", step=15)
    save_checkpoint(ckpt0, bare_model=plain_model, optimizer=plain, scheduler=None, step=15, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    on_model = _PeftLikeWrapper(Tiny())
    _, on = _lv(model=on_model.inner, **kw)
    load_checkpoint(ckpt0, bare_model=on_model, optimizer=on, scheduler=None)
    assert all(bool((st["lvl"] == 1).all()) for st in on._lr_store.values())


def test_select_top_is_the_reference_refresh_with_largest_lambda():
    """lowrank_select='top' keeps the k Ritz pairs of largest λ: the reference refresh(select='top'), the selection the
    lowrank_diag_mm refresh uses; 'kl' stays polon's."""
    from tests.test_forward_est import _stationary
    grads = _stationary()[1]
    out = {}
    for sel in ("kl", "top"):
        m, o = _opt(dense=False, state="fp32", lowrank_select=sel)
        _run(m, o, 1, 40, grads)
        pre = {}
        for idxs, gkey, side, dkey, st, j, i in _members(o):
            Om = torch.cat([o._U(st)[j], o._G(st, idxs, side)[j]], 1).double()
            pre[(gkey, side, j)] = (o._ny_get(st)[j].double().clone(), Om, st["Dw"][j].double().clone(),
                                    o.pair_state[i][dkey].double().clone())
        _force(o)
        for idxs, gkey, side, dkey, st, j, i in _members(o):
            Y, Om, Dw, raw = pre[(gkey, side, j)]
            U, K = refresh(Y, Om, Dw, raw, st["K"].shape[1], select=sel)
            torch.testing.assert_close(st["K"][j].double().sort().values, K.sort().values, rtol=5e-3, atol=0)
            out[(sel, gkey, side, j)] = st["K"][j].clone()
    assert any(not torch.allclose(out[("kl",) + key[1:]], v) for key, v in out.items() if key[0] == "top")


@pytest.mark.parametrize("kw,match", [
    (dict(lowrank_diag_mm=True), "lowrank_level_fit requires.*lowrank_diag_mm off"),
    (dict(precond="product"), "lowrank_level_fit requires.*precond='one-sided'"),
    (dict(cw_merged_keep_split=True), "lowrank_level_fit requires.*cw_merged_keep_split"),
    (dict(cw_merged_fro=False), "lowrank_level_fit requires.*cw_merged_fro"),
    (dict(cw_fold_apply=True), "lowrank_level_fit requires.*cw_fold_apply off"),
    (dict(lowrank_select="largest"), "lowrank_select must be"),
    (dict(lowrank_level_rule="best"), "lowrank_level_rule must be"),
])
def test_level_fit_refuses_unsupported_configurations(kw, match):
    with pytest.raises(ValueError, match=match):
        _opt(dense=False, lowrank_level_fit=True, **{"cw_merged_fro": True, **kw})


def test_level_fit_compiled_step_tracks_eager():
    kw = dict(state="compact", ny="resid8", lowrank_refresh_every=4)
    (me, oe), (mc, oc) = _lv(**kw), _lv(**kw)
    oc.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    _run(me, oe, 1, 14); _run(mc, oc, 1, 14)
    for a, b in zip(me.parameters(), mc.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    for key, st in oc._lr_store.items():
        assert (st["lvl"] - 1).abs().max() > 1e-3
        torch.testing.assert_close(st["lvl"], oe._lr_store[key]["lvl"], rtol=2e-2, atol=0)


def test_level_fit_cli_flags_round_trip():
    from lora_playground.optim import build_optimizer
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    P = make_parser()
    a = P.parse_args([])
    assert a.lowrank_level_fit is False and a.lowrank_select == "kl" and a.lowrank_level_rule == "r1p"
    a = P.parse_args(["--lowrank_level_fit", "--lowrank_select", "top"])
    assert a.lowrank_level_fit is True and a.lowrank_select == "top"
    assert P.parse_args(["--lowrank_level_fit", "--no-lowrank_level_fit"]).lowrank_level_fit is False
    assert {"lowrank_level_fit", "lowrank_select"} <= CONFIG_FIELDS

    def build(**kw):
        torch.manual_seed(0)
        return build_optimizer(Tiny(), optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", lowrank_rank=6, lowrank_oversample=8,
                               lowrank_probe="rademacher", polar_method="polar_express", muon_ns_steps=8,
                               cw_merged_fro=True, **kw)
    o = build()
    assert o.lowrank_level_fit is False and o.lowrank_select == "kl"
    o = build(lowrank_level_fit=True, lowrank_select="top", lowrank_level_rule="ls")
    assert o.lowrank_level_fit is True and o.lowrank_select == "top" and o.lowrank_level_rule == "ls"
    assert build(lowrank_level_fit=True).lowrank_level_rule == "r1p"
