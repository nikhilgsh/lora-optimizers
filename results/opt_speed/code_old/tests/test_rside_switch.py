"""cw_rside_switch_step on LowRankCurvatureWhitenLoRA (kl-lowrank-polar-lora): optimizer steps
t <= S run precond="product", steps t > S run precond="one-sided"; the d-side state continues.

1. Flag off (None) is bitwise the product run.
2. S = 0 equals precond="one-sided" step for step.
3. S >= steps never switches: equals product.
4. S in the middle: equals product up to S, then differs from product; the step after S runs the
   one-sided branch (marker line printed once).
5. Resume across the switch through save_checkpoint / apply_checkpoint equals the uninterrupted run
   (resume before S and after S).
6. Validation: needs precond=product; innovation refused; train.py frac -> step and 'none' parsing.
"""
import copy
import types

import pytest
import torch
from torch import nn

import lora_playground.checkpoint as ckpt_mod
from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from lora_playground.train import _float_or_none, rside_switch_step

PROD = dict(betas=(0.9, 0.999), delta=1e-4, curvature_beta=0.99, ns_steps=8,
            polar_method="polar_express", cw_picard_iters=1, cw_nesterov=True,
            precond_method="gram_ns", higham_iters=8, kl_coupled=True, soap_v=False,
            diag_metric=True, use_polar=True, cw_merged_fro=True)
LRK = dict(lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=4, lowrank_state="compact")
STATE_KEYS = ("Q", "P", "m_A", "m_B", "lrNy_A", "lrNy_B", "lrK_A", "lrK_B")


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


def _run(steps, *, m=None, opt=None, start=1, **kw):
    m = m if m is not None else _model()
    opt = opt if opt is not None else LR(m, lr=1e-2, **PROD, **LRK, **kw)
    traj = []
    for t in range(start, steps + 1):
        _grads(m, t)
        opt.step()
        traj.append([p.detach().clone() for p in m.parameters()])
    return m, opt, traj


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def _state_equal(o0, o1):
    for i in range(len(o0.pairs)):
        for k in STATE_KEYS:
            assert torch.equal(o0.pair_state[i][k].float(), o1.pair_state[i][k].float()), (i, k)


def test_flag_off_is_product_bitwise():
    _, o0, t0 = _run(10, precond="product")
    _, o1, t1 = _run(10, precond="product", cw_rside_switch_step=None)
    assert all(_same(a, b) for a, b in zip(t0, t1))
    _state_equal(o0, o1)
    assert o1.cw_rside_switch_step is None and not o1.rr_identity


def test_switch_at_zero_is_one_sided():
    _, o0, t0 = _run(10, precond="one-sided")
    _, o1, t1 = _run(10, precond="product", cw_rside_switch_step=0)
    assert all(_same(a, b) for a, b in zip(t0, t1))
    _state_equal(o0, o1)
    assert o1.rr_identity and o1.precond == "product"


def test_switch_never_is_product():
    _, o0, t0 = _run(10, precond="product")
    _, o1, t1 = _run(10, precond="product", cw_rside_switch_step=10)
    assert all(_same(a, b) for a, b in zip(t0, t1))
    _state_equal(o0, o1)
    assert not o1.rr_identity


def test_switch_mid_run(capsys):
    S = 5
    _, _, tp = _run(10, precond="product")
    _, o, ts = _run(10, precond="product", cw_rside_switch_step=S)
    assert all(_same(tp[t], ts[t]) for t in range(S))           # steps 1..S identical
    assert not _same(tp[S], ts[S])                              # step S+1 differs
    out = capsys.readouterr().out
    assert out.count("[cw_rside_switch]") == 1 and f"step={S + 1} switch_step={S}" in out
    # after the switch it is the one-sided update applied to the product run's state at S
    m = _model()
    oo = LR(m, lr=1e-2, **PROD, **LRK, precond="product", cw_rside_switch_step=S)
    _run(S, m=m, opt=oo)
    oo.precond = "one-sided"     # a one-sided step from the same state
    _, _, tail = _run(10, m=m, opt=oo, start=S + 1)
    assert all(_same(a, b) for a, b in zip(tail, ts[S:]))


@pytest.mark.parametrize("cut", [3, 7])
def test_resume_across_switch(tmp_path, monkeypatch, cut):
    S, T = 5, 10
    _, o_ref, t_ref = _run(T, precond="product", cw_rside_switch_step=S)
    m, o, _ = _run(cut, precond="product", cw_rside_switch_step=S)
    monkeypatch.setattr(ckpt_mod, "_save_adapter", lambda bare_model, d: None)
    ckpt_mod.save_checkpoint(tmp_path / "ck", bare_model=m, optimizer=o, scheduler=None, step=cut,
                             total_tokens=0, resume_segment=0, cfg_snapshot={})
    m2 = Tiny()
    o2 = LR(m2, lr=1e-2, **PROD, **LRK, precond="product", cw_rside_switch_step=S)
    monkeypatch.setattr(ckpt_mod, "_load_adapter_state",
                        lambda bm, sd: bm.load_state_dict(sd))
    ck = {"ckpt_dir": tmp_path / "ck", "meta": {"step": cut, "total_tokens": 0, "resume_segment": 0}, "payload": ckpt_mod.load_optimizer_payload(tmp_path / "ck"),
          "adapter": copy.deepcopy(m.state_dict())}
    ckpt_mod.apply_checkpoint(ck, bare_model=m2, optimizer=o2)
    _, o2, tail = _run(T, m=m2, opt=o2, start=cut + 1)
    assert all(_same(a, b) for a, b in zip(tail, t_ref[cut:]))
    _state_equal(o_ref, o2)
    assert o2.rr_identity


def test_validation():
    m = _model()
    with pytest.raises(ValueError, match="cw_rside_switch_step"):
        LR(m, lr=1e-2, **PROD, **LRK, precond="one-sided", cw_rside_switch_step=3)
    with pytest.raises(ValueError, match="lowrank_innovation"):
        LR(m, lr=1e-2, **PROD, **LRK, precond="product", cw_rside_switch_step=3,
           lowrank_innovation="current")
    with pytest.raises(ValueError, match=">= 0"):
        LR(m, lr=1e-2, **PROD, **LRK, precond="product", cw_rside_switch_step=-1)


def test_train_frac_to_step():
    a = types.SimpleNamespace(cw_rside_switch_frac=0.35, max_steps=1125)
    assert rside_switch_step(a) == 394
    assert rside_switch_step(types.SimpleNamespace(cw_rside_switch_frac=None, max_steps=1125)) is None
    assert rside_switch_step(types.SimpleNamespace(cw_rside_switch_frac=0.75, max_steps=40)) == 30
    with pytest.raises(ValueError):
        rside_switch_step(types.SimpleNamespace(cw_rside_switch_frac=1.5, max_steps=10))
    assert _float_or_none("none") is None and _float_or_none("0.35") == 0.35


def test_parser_and_build_optimizer_forward():
    from lora_playground.train import make_parser
    from lora_playground.optim import build_optimizer
    p = make_parser()
    assert p.parse_args(["--cw_rside_switch_frac", "none"]).cw_rside_switch_frac is None
    assert p.parse_args(["--cw_rside_switch_frac", "0.35"]).cw_rside_switch_frac == 0.35
    assert p.parse_args([]).cw_rside_switch_frac is None
    o = build_optimizer(_model(), optimizer_type="kl-lowrank-polar-lora", lr=1e-2, precond="product",
                        precond_method="gram_ns", lowrank_rank=3, lowrank_oversample=2,
                        cw_rside_switch_step=7)
    assert o.cw_rside_switch_step == 7
