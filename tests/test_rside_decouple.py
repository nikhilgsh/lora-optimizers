"""Decoupled r side on LowRankCurvatureWhitenLoRA (kl-lowrank-polar-lora): the slots (C_B, C_A)
in the DIRECTION (cw_rside_direction) and in the ESTIMATOR + low-rank sketch (cw_rside_estimator)
chosen separately, the direction-only switch, the C^-p(t) ramp, and a branch resume.

1. Flags off is bitwise product / one-sided; product+product = product, identity+identity = one-sided.
2. estimator=product, direction=identity: step 1 moves the factors exactly as one-sided does and the
   estimator state (Q, P, sketch) exactly as product does; the reverse for identity/product.
3. Direction-only switch: bitwise product up to S; step S+1 has the product estimator state and a
   direction that differs; the tail equals a product-estimator / identity-direction continuation.
4. Ramp: bitwise product up to S; p(t) = (1/2)(1 - (t-S)/R); from S+R on it is the one-sided code
   path (bitwise against a one-sided continuation of the same state); C^-p at p = 1/2 matches the
   gram_ns inverse sqrt and at p = 0 is exactly I.
5. A checkpoint of a product run resumed into a direction-switch optimizer equals the uninterrupted
   direction-switch run (the branch takes the new flags).
"""
import copy
import re

import pytest
import torch
from torch import nn

import lora_playground.checkpoint as ckpt_mod
from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR, gram_ns_inv_sqrt

PROD = dict(betas=(0.9, 0.999), delta=1e-4, curvature_beta=0.99, ns_steps=8,
            polar_method="polar_express", cw_picard_iters=1, cw_nesterov=True,
            precond_method="gram_ns", higham_iters=8, kl_coupled=True, soap_v=False,
            diag_metric=True, use_polar=True, cw_merged_fro=True)
LRK = dict(lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=4, lowrank_state="compact")
EST_KEYS = ("Q", "P", "lrNy_A", "lrNy_B", "lrK_A", "lrK_B")
STATE_KEYS = EST_KEYS + ("m_A", "m_B")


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


def _model():
    torch.manual_seed(0)
    m = Tiny()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    return m


def _grads(m, t):
    g = torch.Generator().manual_seed(1000 + t)
    for p in m.parameters():
        p.grad = torch.randn(p.shape, generator=g)


def _opt(m, **kw):
    return LR(m, lr=1e-2, **PROD, **LRK, **kw)


def _run(steps, *, m=None, opt=None, start=1, **kw):
    m = m if m is not None else _model()
    opt = opt if opt is not None else _opt(m, **kw)
    traj, states = [], []
    for t in range(start, steps + 1):
        _grads(m, t)
        opt.step()
        traj.append([p.detach().clone() for p in m.parameters()])
        states.append(_state(opt))
    return m, opt, traj, states


def _state(o, keys=STATE_KEYS):
    return {(i, k): o.pair_state[i][k].detach().float().clone()
            for i in range(len(o.pairs)) for k in keys}


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def _same_state(a, b, keys=STATE_KEYS):
    return all(torch.equal(a[ik], b[ik]) for ik in a if ik[1] in keys)


def _all_same(ta, tb):
    return len(ta) == len(tb) and all(_same(a, b) for a, b in zip(ta, tb))


# ── 1. off / degenerate settings ───────────────────────────────────────────────────────────────
@pytest.mark.parametrize("precond", ["product", "one-sided"])
def test_flags_off_bitwise(precond):
    _, _, t0, s0 = _run(10, precond=precond)
    _, o1, t1, s1 = _run(10, precond=precond, cw_rside_estimator=None, cw_rside_direction=None,
                         cw_rside_switch_kind="both", cw_rside_ramp_steps=0)
    assert _all_same(t0, t1) and _same_state(s0[-1], s1[-1])
    assert not o1._rside_decoupled


@pytest.mark.parametrize("base", ["product", "one-sided"])
def test_product_product_is_product(base):
    _, _, t0, s0 = _run(10, precond="product")
    _, o1, t1, s1 = _run(10, precond=base, cw_rside_estimator="product", cw_rside_direction="product")
    assert o1._rside_decoupled and not o1.rr_identity
    assert _all_same(t0, t1) and _same_state(s0[-1], s1[-1])


@pytest.mark.parametrize("base", ["product", "one-sided"])
def test_identity_identity_is_one_sided(base):
    _, _, t0, s0 = _run(10, precond="one-sided")
    _, o1, t1, s1 = _run(10, precond=base, cw_rside_estimator="identity", cw_rside_direction="identity")
    assert o1._rside_decoupled and o1.rr_identity
    assert _all_same(t0, t1) and _same_state(s0[-1], s1[-1])


# ── 2. the two off-diagonal cells ──────────────────────────────────────────────────────────────
def test_estimator_product_direction_identity(capsys):
    _, _, tp, sp = _run(10, precond="product")
    _, _, to, so = _run(10, precond="one-sided")
    _, o, tx, sx = _run(10, precond="product", cw_rside_estimator="product", cw_rside_direction="identity")
    assert _same(tx[0], to[0])                                # step-1 move: identity direction
    assert _same_state(sx[0], sp[0], EST_KEYS)                # step-1 estimator: product C^-1
    assert not _same_state(sx[0], so[0], EST_KEYS)
    assert not _same(tx[-1], tp[-1]) and not _same(tx[-1], to[-1])
    out = capsys.readouterr().out
    m = re.search(r"\[cw_rside\] step=1 p_dir=0\.0000 p_est=0\.5000 direction=I estimator=C\^-1 "
                  r"\|whA\(I\)-I\|/sqrt\(r\)=(\S+) \|PAinv-I\|/sqrt\(r\)=(\S+)", out)
    assert m and float(m.group(1)) == 0.0 and float(m.group(2)) > 0.0
    assert out.count("[cw_rside]") == 1                         # constant modes: first step only


def test_estimator_identity_direction_product(capsys):
    _, _, tp, sp = _run(10, precond="product")
    _, _, to, so = _run(10, precond="one-sided")
    _, o, tx, sx = _run(10, precond="product", cw_rside_estimator="identity", cw_rside_direction="product")
    assert _same(tx[0], tp[0])                                # step-1 move: product direction
    assert _same_state(sx[0], so[0], EST_KEYS)                # step-1 estimator: identity, sketch too
    assert not _same_state(sx[0], sp[0], EST_KEYS)
    assert not _same(tx[-1], tp[-1]) and not _same(tx[-1], to[-1])
    out = capsys.readouterr().out
    m = re.search(r"\[cw_rside\] step=1 p_dir=0\.5000 p_est=0\.0000 direction=C\^-1/2 estimator=I "
                  r"\|whA\(I\)-I\|/sqrt\(r\)=(\S+) \|PAinv-I\|/sqrt\(r\)=(\S+)", out)
    assert m and float(m.group(1)) > 0.0 and float(m.group(2)) == 0.0


# ── 3. direction-only switch ───────────────────────────────────────────────────────────────────
def test_direction_only_switch(capsys):
    S, T = 5, 10
    _, _, tp, sp = _run(T, precond="product")
    _, o, ts, ss = _run(T, precond="product", cw_rside_switch_step=S, cw_rside_switch_kind="direction")
    assert _all_same(tp[:S], ts[:S]) and _same_state(sp[S - 1], ss[S - 1])
    assert not _same(tp[S], ts[S])                             # step S+1: the direction changed
    assert _same_state(sp[S], ss[S], ("Q", "P", "lrNy_A", "lrNy_B"))   # ... the estimator did not
    # tail = product-estimator / identity-direction steps from the product state at S
    m = _model()
    oo = _opt(m, precond="product", cw_rside_estimator="product", cw_rside_direction="product")
    _run(S, m=m, opt=oo)
    oo.cw_rside_direction = "identity"
    _, _, tail, _ = _run(T, m=m, opt=oo, start=S + 1)
    assert _all_same(tail, ts[S:])
    out = capsys.readouterr().out
    assert f"[cw_rside] step={S + 1} p_dir=0.0000 p_est=0.5000 direction=I estimator=C^-1" in out


# ── 4. ramp ────────────────────────────────────────────────────────────────────────────────────
def test_ramp(capsys):
    S, R, T = 3, 4, 10
    _, _, tp, sp = _run(T, precond="product")
    m, o, tr, sr = _run(S + R - 1, precond="product", cw_rside_switch_step=S, cw_rside_switch_kind="ramp",
                        cw_rside_ramp_steps=R)
    assert _all_same(tp[:S], tr[:S])
    assert not _same(tp[S], tr[S])
    # p(t) at every step
    for t, want in [(S, 0.5), (S + 1, 0.375), (S + 2, 0.25), (S + 3, 0.125), (S + R, 0.0), (S + R + 5, 0.0)]:
        o._rr_t = t
        assert o._rr_p() == (want, want), (t, o._rr_p())
    out = capsys.readouterr().out
    for t, p in [(S + 1, "0.3750"), (S + 2, "0.2500"), (S + 3, "0.1250")]:
        assert f"[cw_rside] step={t} p_dir={p} p_est={p}" in out
    # from S+R on: the one-sided code path, bitwise against the same state continued as precond=one-sided
    _, o, tail_r, _ = _run(T, m=m, opt=o, start=S + R)
    assert o.rr_identity
    m2, o2, _, _ = _run(S + R - 1, precond="product", cw_rside_switch_step=S, cw_rside_switch_kind="ramp",
                        cw_rside_ramp_steps=R)
    o2._rside_decoupled, o2.cw_rside_switch_step, o2.precond = False, None, "one-sided"
    _, _, tail_o, _ = _run(T, m=m2, opt=o2, start=S + R)
    assert _all_same(tail_r, tail_o)


def test_frac_power_endpoints():
    torch.manual_seed(3)
    m = _model()
    o = _opt(m, precond="product", cw_rside_switch_step=2, cw_rside_switch_kind="ramp", cw_rside_ramp_steps=5)
    X = torch.randn(6, 8, 8)
    C = X @ X.transpose(-2, -1) + 1e-3 * torch.eye(8)
    half = o._rr_frac_power(C, 0.5)
    ref = gram_ns_inv_sqrt(C, nsteps=8, eps=o.delta, eps_relative=True)
    assert torch.allclose(half, ref, rtol=2e-3, atol=2e-3 * ref.abs().max().item())
    assert torch.equal(o._rr_frac_power(C, 0.0), torch.eye(8).expand(6, 8, 8))
    full = o._rr_frac_power(C, 1.0)
    assert torch.allclose(full, half @ half, rtol=1e-4, atol=1e-4 * full.abs().max().item())


# ── 5. branch resume takes the new flags ───────────────────────────────────────────────────────
def test_branch_resume_takes_new_flags(tmp_path, monkeypatch, capsys):
    S, T = 5, 10
    _, o_ref, t_ref, s_ref = _run(T, precond="product", cw_rside_switch_step=S, cw_rside_switch_kind="direction")
    m, o, _, _ = _run(S, precond="product")                    # the shared prefix: plain product, flags off
    monkeypatch.setattr(ckpt_mod, "_save_adapter", lambda bare_model, d: None)
    ckpt_mod.save_checkpoint(tmp_path / "ck", bare_model=m, optimizer=o, scheduler=None, step=S,
                             total_tokens=0, resume_segment=0, cfg_snapshot={})
    m2 = Tiny()
    o2 = _opt(m2, precond="product", cw_rside_switch_step=S, cw_rside_switch_kind="direction")
    monkeypatch.setattr(ckpt_mod, "_load_adapter_state", lambda bm, sd: bm.load_state_dict(sd))
    ck = {"ckpt_dir": tmp_path / "ck", "meta": {"step": S, "total_tokens": 0, "resume_segment": 0},
          "payload": ckpt_mod.load_optimizer_payload(tmp_path / "ck"), "adapter": copy.deepcopy(m.state_dict())}
    ckpt_mod.apply_checkpoint(ck, bare_model=m2, optimizer=o2)
    capsys.readouterr()
    _, o2, tail, st = _run(T, m=m2, opt=o2, start=S + 1)
    assert _all_same(tail, t_ref[S:]) and _same_state(s_ref[-1], st[-1])
    assert f"[cw_rside] step={S + 1} p_dir=0.0000 p_est=0.5000" in capsys.readouterr().out


def test_lineage_fork_allowed_only_with_opt_in():
    from lora_playground.train import _resume_lineage_event
    att = {"attempt_id": "child:1", "checkpoint_identity": "child/task_0"}
    rs = {"attempt_id": "parent:1", "checkpoint_identity": "parent/task_0", "step": 394,
          "total_tokens": 0, "resume_segment": 0, "ckpt_path": "/x/ckpt_step394"}
    with pytest.raises(ValueError, match="lineage mismatch"):
        _resume_lineage_event(att, rs)
    ev = _resume_lineage_event(att, rs, allow_checkpoint_fork=True)
    assert ev["resume_kind"] == "checkpoint_fork" and ev["source_checkpoint_identity"] == "parent/task_0"


# ── validation / wiring ────────────────────────────────────────────────────────────────────────
def test_validation():
    m = _model()
    with pytest.raises(ValueError, match="ramp"):
        _opt(m, precond="product", cw_rside_switch_step=3, cw_rside_switch_kind="ramp")
    with pytest.raises(ValueError, match="needs cw_rside_switch_step"):
        _opt(m, precond="product", cw_rside_switch_kind="direction")
    with pytest.raises(ValueError, match="switch starts from the product"):
        _opt(m, precond="product", cw_rside_switch_step=3, cw_rside_direction="identity")
    with pytest.raises(ValueError, match="precond_method=gram_ns"):
        LR(m, lr=1e-2, **{**PROD, "precond_method": "eigh"}, **LRK, precond="product",
           cw_rside_direction="identity")
    with pytest.raises(ValueError, match="lowrank_innovation"):
        _opt(m, precond="product", cw_rside_direction="identity", lowrank_innovation="current")


def test_parser_and_build_optimizer_forward():
    from lora_playground.train import make_parser
    from lora_playground.optim import build_optimizer
    p = make_parser()
    a = p.parse_args(["--cw_rside_estimator", "product", "--cw_rside_direction", "none",
                      "--cw_rside_switch_kind", "ramp", "--cw_rside_ramp_steps", "170", "--resume_branch",
                      "--eval_extra_steps", "450,550"])
    assert (a.cw_rside_estimator, a.cw_rside_direction, a.cw_rside_switch_kind, a.cw_rside_ramp_steps,
            a.resume_branch, a.eval_extra_steps) == ("product", None, "ramp", 170, True, "450,550")
    d = p.parse_args([])
    assert (d.cw_rside_estimator, d.cw_rside_direction, d.cw_rside_switch_kind, d.cw_rside_ramp_steps,
            d.resume_branch) == (None, None, "both", 0, False)
    o = build_optimizer(_model(), optimizer_type="kl-lowrank-polar-lora", lr=1e-2, precond="product",
                        precond_method="gram_ns", lowrank_rank=3, lowrank_oversample=2,
                        cw_rside_switch_step=7, cw_rside_switch_kind="ramp", cw_rside_ramp_steps=4,
                        cw_rside_estimator=None, cw_rside_direction=None)
    assert (o.cw_rside_switch_step, o.cw_rside_switch_kind, o.cw_rside_ramp_steps) == (7, "ramp", 4)
    o = build_optimizer(_model(), optimizer_type="kl-lowrank-polar-lora", lr=1e-2, precond="product",
                        precond_method="gram_ns", lowrank_rank=3, lowrank_oversample=2,
                        cw_rside_estimator="product", cw_rside_direction="identity")
    assert o._rside_decoupled and o._rr_p() == (0.0, 0.5)
