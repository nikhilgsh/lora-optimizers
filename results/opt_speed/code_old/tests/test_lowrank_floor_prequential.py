"""lowrank_floor_ref="prequential" (LowRankCurvatureWhitenLoRA): the d-side metric M0 + c I with c per pair side chosen
from held-out gradients -- two-fold CV on alternate steps before the first refresh, then one Newton step in log c per
refresh on the prequential likelihood of the window since the last refresh.

Checked: the default (diag_max) and lambda_max runs carry no prequential state; the window statistics (a1, a2) and the
Newton step equal a dense float64 reference; a planted ridge c* (gradients drawn from M0 + c* I) is recovered over a
few windows from a decade-plus away; the first-window CV choice is the minimizer of the dense CV likelihood; a run
through step() is finite and logs its marker; the state round-trips through a checkpoint (bitwise continuation) and a
prequential checkpoint refuses to load into a run that would ignore it.
"""
import math

import pytest
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR, build_optimizer

PROD = dict(kl_coupled=True, soap_v=False, diag_metric=True, use_polar=True, cw_nesterov=True,
            precond_method="gram_ns", cw_picard_iters=1, precond="one-sided", cw_merged_fro=True)


class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class Tiny(nn.Module):
    def __init__(self, d=24):
        super().__init__()
        self.l1 = Lora(d, d - 4, 4)
        self.l2 = Lora(d - 4, d, 4)


def _opt(floor="prequential", d=24, rank=3, **kw):
    torch.manual_seed(0)
    m = Tiny(d)
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    kw.setdefault("lowrank_state", "fp32")
    return m, LR(m, lr=1e-2, **PROD, lowrank_rank=rank, lowrank_oversample=2, lowrank_floor_ref=floor, **kw)


def _steps(m, opt, n):
    t0 = int(opt.pair_state[0]["step"])
    for t in range(t0 + 1, t0 + n + 1):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        opt.step()


@pytest.mark.parametrize("floor", ["diag_max", "lambda_max"])
def test_other_modes_carry_no_prequential_state(floor):
    m, o = _opt(floor, lowrank_refresh_every=4)
    _steps(m, o, 6)
    assert not o._pq_on
    assert not any(k.startswith("lrP") for st in o.pair_state.values() for k in st)


def _plant(o, side="A", c0=1e-4, seed=0):
    """The (24, 20) store's one member: a refreshed state with an orthonormal U, spread K and D0, M_c0 refit."""
    s = o._lr_store[((24, 20), side)]
    d, k = s["Dw"].shape[1], s["K"].shape[1]
    g = torch.Generator().manual_seed(seed)
    U = torch.linalg.qr(torch.randn(d, k, generator=g))[0]
    s["U"][0].copy_(U)
    s["K"][0].copy_(torch.logspace(-3, 2, k))
    s["Dw"][0].copy_(torch.logspace(-5, 0, d)[torch.randperm(d, generator=g)] * 7.0)   # raw scale is irrelevant
    s["nref"][0] = 1
    s["Pc"][0] = c0
    o._lf_refit(s, [0])
    return s


def _dense_M0(o, s):
    """float64 reference of the realized stored metric at the refresh D0 (no ridge)."""
    from scripts.diag.metric_vs_truth import applied_form, used_dense
    Dw = s["Dw"][0].double()
    D0 = Dw / Dw.max()
    Up, Kp = applied_form(s["U"][0].double(), s["K"][0].double())
    return used_dense(D0, Up, Kp)


def test_window_moments_and_newton_step_match_dense():
    m, o = _opt(lowrank_refresh_every=10 ** 9)
    o._pq_fill()
    c0 = 3e-3
    s = _plant(o, c0=c0)
    M = _dense_M0(o, s) + c0 * torch.eye(24, dtype=torch.float64)
    Mi = torch.linalg.inv(M)
    g = torch.Generator().manual_seed(1)
    H = torch.zeros(24, 24, dtype=torch.float64)
    for _ in range(3):
        X = torch.randn(1, 4, 24, generator=g)
        o._pq_observe_moments(s, X, torch.tensor([True]))
        H += X[0].double().T @ X[0].double()
    a1, a2, a3 = ((Mi @ H).trace().item(), (Mi @ Mi @ H).trace().item(), (Mi @ Mi @ Mi @ H).trace().item())
    torch.testing.assert_close(s["Pm"][0].double(), torch.tensor([a1, a2, a3], dtype=torch.float64), rtol=2e-4, atol=0)
    assert s["Pn"].tolist() == [3.0]
    # dense exact Newton step in x = log c
    l1, l2, r1, r2 = Mi.trace().item(), -(Mi @ Mi).trace().item(), a2 / a1, a3 / a1
    Jx = c0 * (l1 - 24 * r1)
    Jxx = Jx + c0 * c0 * (l2 + 24 * (2 * r2 - r1 * r1))
    dx = -Jx / Jxx if Jxx > 0 else -math.copysign(o.PQ_MAX_STEP, Jx)
    dx = max(-o.PQ_MAX_STEP, min(o.PQ_MAX_STEP, dx))
    o._pq_select(s, [0], step=7)
    assert abs(math.log(s["Pc"][0].item() / c0) - dx) < 2e-3
    assert s["Pm"][0].abs().max() == 0 and s["Pn"][0] == 0       # window reset


@pytest.mark.parametrize("c_start", [1e-6, 3e-1])
def test_planted_ridge_recovered_over_windows(c_start):
    """Gradients drawn from N(0, M0 + c* I): the held-out J's minimizer over M0 + c I is c*. From 1.5-2.5 decades
    away the Newton steps (±1 decade trust region) reach it within a few windows."""
    m, o = _opt(lowrank_refresh_every=10 ** 9)
    o._pq_fill()
    s = _plant(o, c0=c_start)
    cstar = 1e-2
    L = torch.linalg.cholesky(_dense_M0(o, s) + cstar * torch.eye(24, dtype=torch.float64)).float()
    g = torch.Generator().manual_seed(2)
    traj = [c_start]
    for w in range(8):
        for _ in range(50):
            X = (torch.randn(1, 64, 24, generator=g) @ L.T) * 0.37            # any overall scale
            o._pq_observe_moments(s, X, torch.tensor([True]))
        o._pq_select(s, [0], step=w)
        o._lf_refit(s, [0])                                                  # the refresh's refit at the new c
        traj.append(s["Pc"][0].item())
    assert abs(math.log10(traj[-1] / cstar)) < 0.15, traj
    assert abs(math.log10(traj[-2] / cstar)) < 0.15, traj                    # settled, not oscillating


def test_first_window_cv_is_the_dense_cv_minimizer():
    m, o = _opt(lowrank_refresh_every=10 ** 9)
    o._pq_fill()
    s = o._lr_store[((24, 20), "A")]
    g = torch.Generator().manual_seed(3)
    v = torch.logspace(-4, 0, 24)
    for t in range(6):
        X = torch.randn(1, 4, 24, generator=g) * v.sqrt()
        o._pq_observe_cv(s, X, torch.tensor([True]))
        o._pq_select_cv()
    assert s["Pk"][0].tolist() == [3.0, 3.0]
    h, nk = s["Ph"][0].double(), s["Pk"][0].double()
    Dn = h / h.amax(-1, keepdim=True)

    def J(c):
        tot = 0.0
        for fa, fb in ((0, 1), (1, 0)):
            Da = Dn[fa] + c
            tot += nk[fb].item() * (Da.log().sum().item() + 24 * math.log((h[fb] / Da).sum().item()))
        return tot
    xs = torch.linspace(math.log(o._pq_cnum), math.log(24 / 1.19e-7), 4000).tolist()
    cbest = math.exp(min(xs, key=lambda x: J(math.exp(x))))
    c = s["Pc"][0].item()
    assert J(c) <= J(cbest) + 1e-3 * abs(J(cbest)) and abs(math.log(c / cbest)) < 0.05, (c, cbest)
    assert c > o._pq_cnum                                  # data moved it off the numerics floor


def test_run_through_step_is_finite_and_marks(capsys):
    m, o = _opt(lowrank_refresh_every=4)
    assert torch.isnan(o._lr_store[((24, 20), "A")]["Pc"]).all()      # unset until the first step / load
    _steps(m, o, 13)                                                   # CV window, then refreshes at 4, 8, 12
    out = capsys.readouterr().out
    assert "[lowrank_floor_ref=prequential] refresh@8" in out
    assert all(torch.isfinite(p).all() for p in m.parameters())
    for s in o._lr_store.values():
        assert (s["Pc"] >= o._pq_cnum).all() and torch.isfinite(s["Pc"]).all()
        assert (s["Pc"] > o._pq_cnum).any()                            # chosen by data, not left at the floor
        assert int(s["nref"].min()) >= 3 and (s["Fn"] == s["nref"]).all()


def test_refusals():
    with pytest.raises(ValueError, match="one-sided"):
        torch.manual_seed(0)
        m = Tiny()
        LR(m, lr=1e-2, **{**PROD, "precond": "product"}, lowrank_rank=3, lowrank_oversample=2,
           lowrank_floor_ref="prequential")
    with pytest.raises(ValueError, match="lowrank_rank > 0"):
        _opt(rank=0)
    with pytest.raises(ValueError, match="prequential"):
        _opt(floor="bogus")


def _ckpt_helpers():
    from tests.test_checkpoint import _PeftLikeWrapper, _ToyModel, _equal_state, _step_once
    return _PeftLikeWrapper, _ToyModel, _equal_state, _step_once


@pytest.mark.parametrize("state", ["fp32", "compact"])
def test_checkpoint_roundtrip_and_refusals(tmp_path, state):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    Wrap, Toy, equal_state, step_once = _ckpt_helpers()

    def make(model, floor):
        return build_optimizer(model, optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", lowrank_rank=2, lowrank_oversample=1,
                               lowrank_refresh_every=2, lowrank_state=state, lowrank_floor_ref=floor)

    def init(model):
        for p in model.parameters():
            nn.init.normal_(p, std=0.3)
        return model

    x, y = torch.randn(2, 8), torch.randn(2, 8)
    torch.manual_seed(0)
    src_model = Wrap(init(Toy()))
    src_opt = make(src_model.inner, "prequential")
    assert src_opt.lowrank_floor_ref == "prequential" and src_opt._pq_on      # via build_optimizer
    for _ in range(5):                                                         # refreshes at 2 and 4, window open
        step_once(src_model.inner, src_opt, x, y)
    assert "lrPc_A" in src_opt.pair_state[0] and float(src_opt.pair_state[0]["lrPn_A"]) == 1.0
    ckpt = ckpt_dir_for_step(tmp_path / "pq", step=5)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src_opt, scheduler=None, step=5,
                    total_tokens=1, resume_segment=0, cfg_snapshot={"command": "test"})
    torch.manual_seed(99)
    dst_model = Wrap(init(Toy()))
    dst_opt = make(dst_model.inner, "prequential")
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst_opt, scheduler=None)
    equal_state(src_opt, dst_opt)
    for _ in range(3):                                                         # crosses the refresh at 6
        step_once(src_model.inner, src_opt, x, y)
        step_once(dst_model.inner, dst_opt, x, y)
    for (k, a), (_, b) in zip(src_model.inner.named_parameters(), dst_model.inner.named_parameters()):
        assert torch.equal(a, b), k
    for floor in ("diag_max", "lambda_max"):
        other = make(Wrap(init(Toy())).inner, floor)
        with pytest.raises(ValueError, match="prequential"):
            load_checkpoint(ckpt, bare_model=Wrap(init(Toy())), optimizer=other, scheduler=None)


def test_lambda_max_checkpoint_into_prequential_continues_its_ridge(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    Wrap, Toy, _, step_once = _ckpt_helpers()

    def make(model, floor):
        return build_optimizer(model, optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", lowrank_rank=2, lowrank_oversample=1,
                               lowrank_refresh_every=2, lowrank_state="fp32", lowrank_floor_ref=floor)
    torch.manual_seed(0)
    src_model = Wrap(Toy())
    for p in src_model.parameters():
        nn.init.normal_(p, std=0.3)
    src = make(src_model.inner, "lambda_max")
    x, y = torch.randn(2, 8), torch.randn(2, 8)
    for _ in range(4):
        step_once(src_model.inner, src, x, y)
    assert all(int(s["Fn"].min()) > 0 for s in src._lr_store.values())
    ckpt = ckpt_dir_for_step(tmp_path / "lm", step=4)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=4,
                    total_tokens=1, resume_segment=0, cfg_snapshot={"command": "test"})
    dst = make(Wrap(Toy()).inner, "prequential")
    load_checkpoint(ckpt, bare_model=Wrap(Toy()), optimizer=dst, scheduler=None)
    for key, s in dst._lr_store.items():
        ref = src._lr_store[key]
        torch.testing.assert_close(s["Pc"], (src._lf_delta() * ref["Fl"]).clamp_min(dst._pq_cnum), rtol=0, atol=0)
