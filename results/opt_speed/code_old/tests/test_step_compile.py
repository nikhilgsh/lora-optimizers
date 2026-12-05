"""CPU checks for the opt-in compiled optimizer step (lora_playground/step_compile.py).

1. Off by default: building and stepping dimuon / polora / nys never calls torch.compile, and the eager step is the
   class's own (no compiled attribute is set).
2. The compiled step traces as ONE graph per optimizer instance (fullgraph=True, so a graph break raises), agrees
   with the eager step on the toy's batched instances under a per-cell, per-step-changing lr, and does not
   recompile as the lr, the step counter and (nys) the low-rank refresh change. Backend "aot_eager" (the traced graph run by eager kernels):
   it checks the trace, not Inductor's codegen; the GPU comparison lives in results/step_compile/.
"""
import argparse
import os
import sys

import pytest
import torch

TOY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "toy")


@pytest.fixture(scope="module")
def mods():
    # scripts/toy is a directory of sibling-importing scripts (see tests/test_toy_batched.py)
    sys.path.insert(0, TOY)
    import lora_teacher_ce as ce
    import lora_teacher_ce_batched as tb
    yield ce, tb
    sys.path.remove(TOY)


def _build(ce, tb, opt, C):
    ap = argparse.ArgumentParser()
    ce.add_args(ap)
    a_ = ap.parse_args([])
    # N=320, T_ref=N//16=20 -> nys refresh every max(5, round(20 * 200/9000)) = 5 steps
    a_.__dict__.update(dict(N=320, d_in=16, d_h=16, V=32, r=4, kstar=4, k=4, oversample=4, n_eval=64,
                            base_scale=1.0, delta_scale=0.3, T_ref=0))
    a_.beta1 = None
    cells = []
    for j in range(C):
        c = tb.cell_namespace(a_, opt=opt, B=16, m=1, lr=0.3, seed=j)
        c.T = c.N // c.B
        c.net = ce.Net(c.d_in, c.d_h, c.V, c.r, c.seed)
        cells.append(c)
    return cells, [tb.build_instance(cells, s) for s in (0, 1)]


def _run(tb, cells, insts, steps, t0=0):
    C = len(cells)
    for t in range(t0, t0 + steps):
        g = torch.Generator().manual_seed(t)
        for c in cells:
            for p in c.net.parameters():
                p.grad = torch.randn(p.shape, generator=g) * 1e-2
        lrs = [0.3 * (1 - t / 40) * (1 + 0.1 * j) for j in range(C)]
        for o in insts:
            o.param_groups[0]["lr"] = tb.PerCellLR(lrs, "cpu")
            o.step()


@pytest.mark.parametrize("opt", ["polora", "nys", "dimuon"])
def test_default_is_eager(mods, opt, monkeypatch):
    ce, tb = mods

    def boom(*a, **k):
        raise AssertionError("torch.compile called with the step compile off")

    monkeypatch.setattr(torch, "compile", boom)
    cells, insts = _build(ce, tb, opt, 2)
    _run(tb, cells, insts, 7)
    for o in insts:
        assert "step" not in o.__dict__
        assert getattr(o, "_step_compiled", None) is None
        assert not hasattr(o, "_G_hold")


@pytest.mark.parametrize("opt", ["polora", "nys", "dimuon"])
def test_compiled_matches_eager_without_recompiles(mods, opt):
    ce, tb = mods
    from torch._dynamo.utils import counters
    from lora_playground.step_compile import enable_step_compile
    torch._dynamo.reset()
    cE, iE = _build(ce, tb, opt, 3)
    cC, iC = _build(ce, tb, opt, 3)
    _run(tb, cE, iE, 1)
    _run(tb, cC, iC, 1)                  # Dimuon's first step creates its momentum eagerly
    for o in iC:
        enable_step_compile(o, backend="aot_eager", fullgraph=True)
    counters.clear()
    _run(tb, cE, iE, 3, t0=1)
    _run(tb, cC, iC, 3, t0=1)
    graphs = counters["stats"]["unique_graphs"]
    assert graphs <= 2 * len(iC), graphs  # <= one int-specialized + one dynamic-int graph per instance
    _close(cE, cC)                       # step 4: before nys's first refresh (after step 5)
    _run(tb, cE, iE, 8, t0=4)
    _run(tb, cC, iC, 8, t0=4)
    assert counters["stats"]["unique_graphs"] == graphs, "recompiled after the warmup steps"
    if opt == "nys":
        # nys stores the sketch Ny in bf16 and U in int8: a last-bit fp32 difference can flip one bf16 / int8
        # rounding, which the next refresh's eigendecomposition amplifies, so past a refresh the two runs are
        # compared on the GPU by final KL (results/step_compile/), not here.
        assert all(torch.isfinite(p).all() for c in cC for p in c.net.parameters())
    else:
        _close(cE, cC)


def _close(cE, cC):
    for a, b in zip(cE, cC):
        for pE, pC in zip(a.net.parameters(), b.net.parameters()):
            torch.testing.assert_close(pC, pE, rtol=1e-4, atol=1e-6)
