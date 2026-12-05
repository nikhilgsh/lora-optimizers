"""precond="one-sided" on LowRankCurvatureWhitenLoRA (kl-lowrank-polar-lora), and the
hold_power lr schedule.

One-sided: C_B = C_A = I_r on the r side, in the direction AND in the estimators (the q, p
diagonals and the Nystrom sketch); the d-side diag + rank-k metric is unchanged.

1. One-sided equals the PRODUCT code path with its r x r whiteners forced to I (the Gram
   Newton-Schulz inverse-sqrt patched to return I, and the rank-k Gram term dropped), across
   refreshes, with and without the merged Frobenius rule.
2. Before the first refresh it equals CurvatureWhitenLoRA's existing one-sided branch.
3. The sketch is actually fed (Ny moves, refreshes happen) on the one-sided branch.
4. pair_state keys are the product branch's (checkpoint layout unchanged).
5. lowrank_innovation needs the product branch.
6. hold_power lr trace: peak for t < T/4, then peak (1-u)^2; resumes through state_dict.
"""
import types

import pytest
import torch
from torch import nn

import lora_playground.optim as optim_mod
from lora_playground.optim import CurvatureWhitenLoRA, LowRankCurvatureWhitenLoRA as LR
from lora_playground.train import build_scheduler, hold_power_lambda, validate_schedule_args

PROD = dict(betas=(0.9, 0.999), delta=1e-4, curvature_beta=0.99, ns_steps=8,
            polar_method="polar_express", cw_picard_iters=1, cw_nesterov=True,
            precond_method="gram_ns", higham_iters=8, kl_coupled=True, soap_v=False,
            diag_metric=True, use_polar=True)
LRK = dict(lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=4, lowrank_state="fp32")


class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = Lora(24, 20, 4)
        self.l2 = Lora(20, 24, 4)


def _run(cls, steps, **kw):
    torch.manual_seed(0)
    m = Tiny()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    opt = cls(m, lr=1e-2, **PROD, **kw)
    for t in range(1, steps + 1):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        opt.step()
    return m, opt


def _identity_isqrt(S, *a, **k):
    return torch.eye(S.shape[-1], dtype=S.dtype, device=S.device).expand_as(S).clone()


@pytest.mark.parametrize("mfro", [False, True])
def test_one_sided_equals_product_path_with_identity_whiteners(monkeypatch, mfro):
    m1, o1 = _run(LR, 10, precond="one-sided", cw_merged_fro=mfro, **LRK)
    assert o1.rr_identity and o1.precond == "one-sided"
    # product path with C_B, C_A forced to I: the r x r inverse-sqrt returns I (so the
    # whitening, PAinv/QBinv in the q, p updates and the sketch's C^-1 are I), and the
    # rank-k Gram term (only feeds the Grams the patched inverse-sqrt now ignores) is moot.
    monkeypatch.setattr(optim_mod, "gram_ns_inv_sqrt", _identity_isqrt)
    m0, o0 = _run(LR, 10, precond="product", cw_merged_fro=mfro, **LRK)
    assert not o0.rr_identity
    assert int(o1.pair_state[0]["lrnref_A"]) == 2          # refreshed at steps 4, 8
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(p1, p0, rtol=1e-6, atol=1e-7)
    for s0, s1 in ((o0.pair_state[i], o1.pair_state[i]) for i in range(len(o0.pairs))):
        for k in ("Q", "P", "lrU_A", "lrK_A", "lrNy_A", "lrU_B", "lrK_B", "lrNy_B"):
            torch.testing.assert_close(s1[k], s0[k], rtol=1e-6, atol=1e-7)


def test_one_sided_before_refresh_is_base_one_sided():
    m0, _ = _run(CurvatureWhitenLoRA, 5, precond="one-sided")
    m1, _ = _run(LR, 5, precond="one-sided", lowrank_rank=3, lowrank_oversample=2,
                 lowrank_refresh_every=10 ** 9, lowrank_state="fp32")
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(p1, p0, rtol=1e-5, atol=1e-6)


def test_one_sided_differs_from_product_and_feeds_the_sketch():
    m0, _ = _run(LR, 10, precond="product", **LRK)
    m1, o1 = _run(LR, 10, precond="one-sided", **LRK)
    assert any((p0 - p1).abs().max() > 1e-6 for p0, p1 in zip(m0.parameters(), m1.parameters()))
    st = o1.pair_state[0]
    assert st["lrNy_A"].abs().max() > 0 and (st["lrK_A"] != 1).any()
    assert all(torch.isfinite(p).all() for p in m1.parameters())


@pytest.mark.parametrize("state", ["fp32", "compact"])
def test_one_sided_pair_state_keys_match_product(state):
    kw = {**LRK, "lowrank_state": state}
    _, o0 = _run(LR, 6, precond="product", **kw)
    _, o1 = _run(LR, 6, precond="one-sided", **kw)
    for s0, s1 in ((o0.pair_state[i], o1.pair_state[i]) for i in range(len(o0.pairs))):
        assert set(s0) == set(s1)
        for k in s0:
            if torch.is_tensor(s0[k]):
                assert s0[k].shape == s1[k].shape and s0[k].dtype == s1[k].dtype, k


def test_innovation_requires_product():
    with pytest.raises(ValueError, match="precond='product'"):
        _run(LR, 0, precond="one-sided", lowrank_innovation="current", **LRK)


def test_factorwise_still_refused():
    with pytest.raises(ValueError):
        _run(LR, 0, precond="factorwise", **LRK)


# ── hold_power schedule ───────────────────────────────────────────────────────
def _args(**kw):
    base = dict(lr_scheduler_type="hold_power", warmup_steps=0, max_steps=1125,
                hold_frac=0.25, decay_power=2.0)
    return types.SimpleNamespace(**{**base, **kw})


def _trace(args, peak=0.34, n=None):
    p = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=peak)
    sch = build_scheduler(args, opt)
    out = []
    for _ in range(n or args.max_steps):
        out.append(opt.param_groups[0]["lr"])    # the lr this step's update uses
        opt.step(); sch.step()
    return out, opt, sch


def test_hold_power_trace():
    T, peak = 1125, 0.34
    tr, _, _ = _trace(_args(), peak)
    H = 0.25 * T
    for t, lr in enumerate(tr):
        u = max(0.0, (t - H) / (T - H))
        want = peak if t < H else peak * (1 - u) ** 2
        assert abs(lr - want) < 1e-12, (t, lr, want)
    assert tr[0] == peak and tr[281] == peak and tr[282] < peak     # hold covers t < 281.25
    assert tr[-1] < 1e-5 and hold_power_lambda(T, max_steps=T, hold_frac=0.25, decay_power=2) == 0


def test_hold_power_resumes_through_state_dict():
    a = _args(max_steps=40)
    full, _, _ = _trace(a)
    part, opt, sch = _trace(a, n=17)
    sd = sch.state_dict()
    p = nn.Parameter(torch.zeros(1))
    opt2 = torch.optim.SGD([p], lr=0.34)
    sch2 = build_scheduler(a, opt2)
    sch2.load_state_dict(sd)
    for g in opt2.param_groups:
        g["lr"] = sch2.get_last_lr()[0]
    rest = []
    for _ in range(40 - 17):
        rest.append(opt2.param_groups[0]["lr"]); opt2.step(); sch2.step()
    assert part + rest == pytest.approx(full, abs=1e-15)


def test_cosine_warmup0_trace_decays_to_zero():
    import math
    tr, opt, _ = _trace(_args(lr_scheduler_type="cosine", hold_frac=None, decay_power=None), 0.34)
    for t, lr in enumerate(tr):
        assert abs(lr - 0.34 * 0.5 * (1 + math.cos(math.pi * t / 1125))) < 1e-12
    assert opt.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-15)


def test_schedule_args_validation():
    with pytest.raises(ValueError, match="requires"):
        validate_schedule_args(_args(decay_power=None))
    with pytest.raises(ValueError, match="only apply"):
        validate_schedule_args(_args(lr_scheduler_type="linear"))
    with pytest.raises(ValueError, match="warmup"):
        validate_schedule_args(_args(warmup_steps=-1))
    with pytest.raises(ValueError, match="warmup"):
        validate_schedule_args(_args(warmup_steps=1125))
    validate_schedule_args(_args(warmup_steps=56))
    validate_schedule_args(_args(lr_scheduler_type="linear", hold_frac=None, decay_power=None))


def test_loader_schedule_id():
    from lora_playground.loader import derive_schedule as schedule_id
    cfg = {"lr_scheduler_type": "hold_power", "warmup_steps": 0, "max_steps": 1125,
           "hold_frac": 0.25, "decay_power": 2.0}
    assert schedule_id(cfg) == "hold0.25_pow2/T1125"


def _hold_power_reference(step, *, max_steps, hold_frac, decay_power):
    """The schedule before warmup support, verbatim."""
    H = hold_frac * max_steps
    if step < H:
        return 1.0
    u = (step - H) / max(max_steps - H, 1e-12)
    return max(0.0, 1.0 - u) ** decay_power


@pytest.mark.parametrize("hold_frac,decay_power", [(0.25, 1.0), (0.5, 1.0), (0.25, 2.0), (0.0, 1.0)])
def test_hold_power_warmup0_is_bitwise_the_old_schedule(hold_frac, decay_power):
    T = 1125
    for step in range(T + 2):
        assert hold_power_lambda(step, max_steps=T, hold_frac=hold_frac, decay_power=decay_power, warmup_steps=0) \
            == _hold_power_reference(step, max_steps=T, hold_frac=hold_frac, decay_power=decay_power)
    tr, _, _ = _trace(_args(hold_frac=hold_frac, decay_power=decay_power))
    ref = [0.34 * _hold_power_reference(s, max_steps=T, hold_frac=hold_frac, decay_power=decay_power)
           for s in range(T)]
    assert tr == ref


def test_hold_power_warmup_ramp():
    """W = 56: update t = step + 1 uses peak * t / 56 for t <= 56 (schedule_free's sf_warmup_steps convention),
    then the unchanged hold/decay."""
    T, W = 1125, 56
    tr, _, _ = _trace(_args(hold_frac=0.25, decay_power=1.0, warmup_steps=W))
    assert tr[0] == pytest.approx(0.34 / W) and tr[W - 1] == pytest.approx(0.34) and tr[W] == pytest.approx(0.34)
    assert tr[9] == pytest.approx(0.34 * 10 / W)
    old = [0.34 * _hold_power_reference(s, max_steps=T, hold_frac=0.25, decay_power=1.0) for s in range(T)]
    assert tr[W:] == old[W:]
