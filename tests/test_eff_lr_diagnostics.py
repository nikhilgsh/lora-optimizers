"""Merged-rule effective-lr diagnostics (optim.EFF_LR_FIELDS) in CurvatureWhitenLoRA's basic-diagnostics
`optim_step` event: read-only (the step is bitwise unchanged), eps_eff = ||Δ|| / ||u|| per pair and side, keys
present per module type. CPU, tiny."""
import json

import pytest
import torch
import torch.nn as nn

import lora_playground.optim as optim
from lora_playground.optim import EFF_LR_FIELDS, CurvatureWhitenLoRA, LowRankCurvatureWhitenLoRA  # noqa: F401


class _LoraLin(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = _LoraLin(32, 16, 4)
        self.up_proj = _LoraLin(16, 48, 4)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Block(), _Block()])


def _run(n_steps=3, log=False, lpm=1.0, monkeypatch=None, calls=None):
    torch.manual_seed(0)
    model = _Model()
    opt = CurvatureWhitenLoRA(
        model, lr=1e-2, use_polar=True, kl_coupled=True, diag_metric=True, soap_v=False, cw_nesterov=True,
        delta=1e-4, precond_method="gram_ns", polar_method="polar_express", cw_merged_fro=True,
        lora_plus_multiplier=lpm, log_basic_diagnostics=log, diagnostics_every=1)
    g = torch.Generator().manual_seed(1)
    deltas = []
    for _ in range(n_steps):
        pre = [(A.detach().clone(), B.detach().clone()) for A, B in opt.pairs]
        for A, B in opt.pairs:
            A.grad = torch.randn(A.shape, generator=g)
            B.grad = torch.randn(B.shape, generator=g)
        if calls is not None:
            calls.clear()
        opt.step()
        deltas.append([(A.detach() - A0, B.detach() - B0) for (A, B), (A0, B0) in zip(opt.pairs, pre)])
    return opt, deltas


def test_diagnostics_do_not_change_the_step():
    _, off = _run(log=False)
    _, on = _run(log=True)
    for so, sn in zip(off, on):
        for (a1, b1), (a2, b2) in zip(so, sn):
            assert torch.equal(a1, a2) and torch.equal(b1, b2)


@pytest.mark.parametrize("lpm", [1.0, 4.0])
def test_eps_eff_matches_independent_recompute(monkeypatch, lpm):
    """u is captured at the merged_fro_step call itself; Δ from the parameter change."""
    calls = []
    real = optim.merged_fro_step

    def spy(A, B, WA, WB, *a, **k):
        out = real(A, B, WA, WB, *a, **k)
        calls.append((WA.detach().clone(), WB.detach().clone(), out[2].detach().clone()))
        return out

    monkeypatch.setattr(optim, "merged_fro_step", spy)
    opt, deltas = _run(n_steps=2, log=True, lpm=lpm, calls=calls)
    rec = opt._last_eff_lr
    # map stacked call order to pair indices: groups in first-member order, as _pair_groups
    order = [i for ix in opt._pair_groups().values() for i in ix]
    flat = [(uA, uB, s) for WA, WB, S in calls for uA, uB, s in zip(WA, WB, S)]
    assert rec["pair"] == order and len(flat) == len(order)
    for j, i in enumerate(order):
        dA, dB = deltas[-1][i]
        uA, uB, s = flat[j]
        epsA = (dA.norm() / uA.norm()).item()
        epsB = (dB.norm() / uB.norm()).item()
        assert rec["eps_eff_A"][j] == pytest.approx(epsA, rel=1e-5)
        assert rec["eps_eff_B"][j] == pytest.approx(epsB, rel=1e-5)
        assert rec["s"][j] == pytest.approx(s.item(), rel=1e-6)
        # fro rule: eps_A = s / ||W_A||, eps_B = lora_plus s / ||W_B||
        assert epsA == pytest.approx(s.item() / uA.norm().item(), rel=1e-5)
        assert epsB == pytest.approx(lpm * s.item() / uB.norm().item(), rel=1e-5)


def test_keys_present_in_optim_step_event(capsys):
    _run(n_steps=1, log=True)
    events = [json.loads(l) for l in capsys.readouterr().out.splitlines() if l.startswith("{")]
    ev = [e for e in events if e.get("event") == "optim_step"]
    assert ev, "no optim_step event"
    eff = ev[-1]["eff_lr"]
    assert eff["lr"] == pytest.approx(1e-2) and eff["n_pairs"] == 4
    assert set(eff["by_module"]) == {"q_proj", "up_proj"}
    for summ in list(eff["by_module"].values()) + [eff["all"]]:
        assert set(summ) == set(EFF_LR_FIELDS)
        for v in summ.values():
            assert set(v) == {"median", "q10", "q90"}
            assert v["q10"] <= v["median"] <= v["q90"]


def test_off_logs_nothing(capsys):
    opt, _ = _run(n_steps=1, log=False)
    assert opt._last_eff_lr is None
    assert "eff_lr" not in capsys.readouterr().out
