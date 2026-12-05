"""CPU checks for the CE LoRA toy's knob-map knobs (scripts/toy/lora_teacher_ce.py):

1. n_layers (depth): the default 2 and an explicit 2 build today's problem and Net bit for bit; at 4 the first / last
   layers' base, teacher and init are unchanged, the forward is the chain, and the batched runner's L = 4 cell matches
   a single-cell reference loop over the whole net.
2. teacher_flat_frac (two-part teacher): unset = today's teacher bit for bit; set, the output signal energy is kept
   and the input-side energy inside Σ_x's top-k eigenspace falls as the flat fraction rises.
3. teacher_out_exp (output-side exponent): 0 = today's teacher bit for bit; > 0 keeps both deltas' output signal
   energies and moves D2's row energy toward rare (low-curvature) classes.
4. Batched runner: every knob passed explicitly at its default gives the same finals as not passing it.
"""
import argparse
import math
import os
import sys

import pytest
import torch
import torch.nn as nn

TOY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "toy")
DEFAULTS = dict(n_layers=2, teacher_flat_frac=None, teacher_out_exp=0.0)


@pytest.fixture(scope="module")
def mods():
    # scripts/toy holds sibling-importing scripts, not a package (as in tests/test_toy_batched.py)
    sys.path.insert(0, TOY)
    import lora_teacher as lt
    import lora_teacher_ce as ce
    import lora_teacher_ce_batched as tb
    yield lt, ce, tb
    sys.path.remove(TOY)


def g_ns(ce, **over):
    ap = argparse.ArgumentParser()
    ce.add_args(ap)
    a_ = ap.parse_args([])
    a_.__dict__.update(dict(a=1.5, beta=0.15, base_scale=1.0, delta_scale=0.3, n_eval=64))   # sweep G problem
    a_.__dict__.update(over)
    return a_


def pre_knob(a_):
    """make_problem's teacher before any knob existed (same generator, same draw order)."""
    g = torch.Generator().manual_seed(20_000 + a_.problem_seed)
    d_in, d_h, V = a_.d_in, a_.d_h, a_.V
    Vx, _ = torch.linalg.qr(torch.randn(d_in, d_in, generator=g))
    W1 = torch.randn(d_h, d_in, generator=g) / math.sqrt(d_in)
    W2 = torch.randn(V, d_h, generator=g) * (a_.base_scale / math.sqrt(d_h))
    shape = torch.arange(1, d_in + 1, dtype=torch.float32) ** ((1 - a_.beta) / 2)
    D1 = (torch.randn(d_h, a_.kstar, generator=g) / math.sqrt(a_.kstar)) @ \
        ((torch.randn(a_.kstar, d_in, generator=g) * shape[None, :]) @ Vx.T) / math.sqrt(d_in)
    D2 = (torch.randn(V, a_.kstar, generator=g) / math.sqrt(a_.kstar)) @ \
        (torch.randn(a_.kstar, d_h, generator=g) / math.sqrt(d_h))
    return dict(Vx=Vx, W1=W1, W2=W2, T1=W1 + a_.delta_scale * D1, T2=W2 + a_.delta_scale * D2)


def lam_of(a_):
    lam = torch.arange(1, a_.d_in + 1, dtype=torch.float32) ** (-a_.a)
    return lam / lam.mean()


def test_defaults_bit_identical(mods):
    _, ce, _ = mods
    ref = pre_knob(g_ns(ce))
    base = ce.make_problem(g_ns(ce), "cpu")
    for over in (DEFAULTS, dict(n_layers=2), dict(teacher_flat_frac=None), dict(teacher_out_exp=0.0)):
        pb = ce.make_problem(g_ns(ce, **over), "cpu")
        assert "Ws" not in pb and "Ts" not in pb
        for k in ref:
            assert torch.equal(pb[k], ref[k]), (over, k)
        assert torch.equal(pb["x_eval"], base["x_eval"]) and torch.equal(pb["p_eval"], base["p_eval"])


def test_net_default_bit_identical(mods):
    lt, ce, _ = mods
    g = torch.Generator().manual_seed(7)
    m1, m2 = lt.LoRALin(256, 256, 16, 16, g), lt.LoRALin(256, 512, 16, 16, g)
    for net in (ce.Net(256, 256, 512, 16, 7), ce.Net(256, 256, 512, 16, 7, n_layers=2)):
        got = list(net.parameters())
        want = list(m1.parameters()) + list(m2.parameters())
        assert len(got) == len(want) and all(torch.equal(a, b) for a, b in zip(got, want))


def test_depth4_problem_and_forward(mods):
    _, ce, _ = mods
    a2, a4 = g_ns(ce), g_ns(ce, n_layers=4)
    p2, p4 = ce.make_problem(a2, "cpu"), ce.make_problem(a4, "cpu")
    for k in ("W1", "W2", "T1", "T2", "Vx"):
        assert torch.equal(p2[k], p4[k]), k
    assert len(p4["Ws"]) == len(p4["Ts"]) == 4
    for Q in p4["Ws"][1:3]:                                          # orthogonal middle base
        assert torch.allclose(Q @ Q.T, torch.eye(Q.shape[0]), atol=1e-5)
    n2, n4 = ce.Net(256, 256, 512, 16, 3), ce.Net(256, 256, 512, 16, 3, n_layers=4)
    for a, b in ((n2.m1, n4.m1), (n2.m2, n4.m4)):                    # first / last init unchanged
        assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
    with torch.no_grad():
        for m in n4.mods():
            m.lora_B["default"].weight.normal_(0, 0.05)
        x = torch.randn(8, 256)
        h = x
        for W, m in zip(p4["Ws"], n4.mods()):
            h = h @ (W + m.dW()).T
        assert torch.allclose(n4.logits(x, p4), h + p4["b"], atol=1e-5)
    # teacher chain: the sampled soft labels follow T4 T3 T2 T1 x
    g = torch.Generator().manual_seed(0)
    x, p = ce.sample(p4, a4, 32, g, "cpu")
    g = torch.Generator().manual_seed(0)
    torch.randn(32, 256, generator=g)
    u = (torch.rand(32, generator=g) * 2 - 1) * math.log(a4.tau_max)
    z = x
    for T_ in p4["Ts"]:
        z = z @ T_.T
    assert torch.allclose(p, torch.softmax(z / torch.exp(u)[:, None] + p4["b"], -1), atol=1e-6)


def _top_frac(D, Vx, k, lam):
    """Share of the output signal energy tr(D Σ_x Dᵀ) carried by Σ_x's top-k eigen-directions."""
    e = ((D.double() @ Vx.double()) ** 2).sum(0) * lam.double()
    return (e[:k].sum() / e.sum()).item()


def test_two_part_teacher(mods):
    _, ce, _ = mods
    a0 = g_ns(ce)
    lam = lam_of(a0)
    p0 = ce.make_problem(a0, "cpu")
    D0 = (p0["T1"] - p0["W1"]) / a0.delta_scale
    E0 = ce._energy(D0, p0["Vx"], lam)
    fr = {}
    for f in (0.3, 0.7):
        a_ = g_ns(ce, teacher_flat_frac=f)
        pb = ce.make_problem(a_, "cpu")
        D = (pb["T1"] - pb["W1"]) / a_.delta_scale
        assert abs(ce._energy(D, pb["Vx"], lam) / E0 - 1) < 1e-4
        assert torch.equal(pb["T2"], p0["T2"]) and torch.equal(pb["W1"], p0["W1"])
        fr[f] = _top_frac(D, pb["Vx"], a_.kstar, lam)
        assert abs(fr[f] - (1 - f)) < 0.1, (f, fr[f])                 # top part carries ≈ 1 - f of the signal
    assert fr[0.3] > fr[0.7] > _top_frac(D0, p0["Vx"], a0.kstar, lam)
    with pytest.raises(AssertionError):
        ce.make_problem(g_ns(ce, teacher_flat_frac=0.3, teacher_input_align=1.0), "cpu")


def test_output_exponent(mods):
    _, ce, _ = mods
    a0 = g_ns(ce)
    lam = lam_of(a0)
    p0 = ce.make_problem(a0, "cpu")
    D10, D20 = (p0["T1"] - p0["W1"]) / 0.3, (p0["T2"] - p0["W2"]) / 0.3
    Lh = p0["W1"].double() @ p0["Vx"].double() * lam.double().sqrt()[None, :]
    e2 = lambda D: ((D.double() @ Lh) ** 2).sum().item()
    tail = lambda D: (D[D.shape[0] // 2:].double() ** 2).sum().item() / (D.double() ** 2).sum().item()
    prev = tail(D20)
    for eps in (1.0, 2.0):
        pb = ce.make_problem(g_ns(ce, teacher_out_exp=eps), "cpu")
        D1, D2 = (pb["T1"] - pb["W1"]) / 0.3, (pb["T2"] - pb["W2"]) / 0.3
        assert abs(ce._energy(D1, pb["Vx"], lam) / ce._energy(D10, p0["Vx"], lam) - 1) < 1e-4
        assert abs(e2(D2) / e2(D20) - 1) < 1e-4
        assert tail(D2) > prev                                     # energy moves to rare classes
        prev = tail(D2)


def tiny_ns(ce, **over):
    ap = argparse.ArgumentParser()
    ce.add_args(ap)
    a_ = ap.parse_args([])
    a_.__dict__.update(dict(N=400, d_in=16, d_h=16, V=32, r=4, kstar=4, k=4, oversample=4, n_eval=256,
                            base_scale=1.0, delta_scale=0.3, T_ref=0))
    a_.__dict__.update(over)
    return a_


def _cells(tb, base, **knobs):
    return [tb.cell_namespace(base, opt=o, B=16, m=2, lr=lr, seed=s, beta1=None, step_compile=False, **knobs)
            for o, lr in (("dimuon", 0.01), ("nys", 0.3), ("dimuon_mfro", 0.3)) for s in (0, 1)]


def test_batched_explicit_defaults(mods):
    _, ce, tb = mods
    base = tiny_ns(ce)
    r0 = tb.run_batch(_cells(tb, base), "cpu", rec_fracs=[0.5, 1.0])
    r1 = tb.run_batch(_cells(tb, base, **DEFAULTS), "cpu", rec_fracs=[0.5, 1.0])
    assert [r["final"] for r in r0] == [r["final"] for r in r1]
    assert [r["curve"] for r in r0] == [r["curve"] for r in r1]


def test_batched_depth4_matches_single_cell(mods):
    """One L = 4 dimuon cell inside a batch with other cells vs the single-cell loop over the whole net."""
    from lora_playground.train import build_optimizer_from_args, build_scheduler, make_parser
    lt, ce, tb = mods
    base = tiny_ns(ce, n_layers=4)
    c = tb.cell_namespace(base, opt="dimuon", B=16, m=2, lr=0.01, seed=0, beta1=None, step_compile=False)
    pb = ce.make_problem(c, "cpu")
    net = ce.Net(c.d_in, c.d_h, c.V, c.r, c.seed, 4)
    T = c.N // c.B
    args = make_parser().parse_args(tb.cell_argv(c, c.lr, T))
    optim, _ = build_optimizer_from_args(args, net, args.optimizer, None, None)
    sched = build_scheduler(args, optim)
    g = torch.Generator().manual_seed(1_000_000 + c.seed)
    init = ce.evaluate(net, pb)[0]
    for t in range(T):
        x, p = ce.sample(pb, c, c.B * c.m, g, "cpu")
        y = torch.multinomial(p, 1, generator=g).squeeze(1)
        loss = nn.functional.cross_entropy(net.logits(x, pb), y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        sched.step()
    ref = ce.evaluate(net, pb)[0]
    others = [tb.cell_namespace(base, opt="dimuon", B=16, m=2, lr=0.03, seed=1, beta1=None, step_compile=False),
              tb.cell_namespace(base, opt="nys_mfro", B=16, m=2, lr=0.3, seed=0, beta1=None, step_compile=False)]
    res = tb.run_batch([c] + others, "cpu", rec_fracs=[1.0])
    assert ref < init
    assert abs(res[0]["final"] - ref) <= 1e-4 * abs(ref), (res[0]["final"], ref)
    assert all(r["final"] is not None and r["final"] < init for r in res)
    assert res[0]["knobs"]["n_layers"] == 4


def test_depth4_probes_run(mods):
    """sigcurv + persist probes at n_layers 4 report every module; at L = 2 the L-generic path is not taken."""
    _, ce, tb = mods
    base = tiny_ns(ce, n_layers=4, N=160)
    c = tb.cell_namespace(base, opt="dimuon_mfro", B=16, m=2, lr=0.3, seed=0, beta1=None, step_compile=False,
                          sc_fracs=[0.5, 1.0], pers=True)
    import lora_teacher_ce_batched as tb_
    old = tb_.SIGCURV_N
    tb_.SIGCURV_N = 512
    try:
        r = tb.run_batch([c], "cpu", rec_fracs=[1.0])[0]
    finally:
        tb_.SIGCURV_N = old
    sc = [p for p in r["probes"] if p["kind"] == "sigcurv"]
    assert len(sc) == 2 and all(f"m{k}" in sc[0] and "pp_A" in sc[0][f"m{k}"] for k in range(1, 5))
    pr = next(p for p in r["probes"] if p["kind"] == "persist")
    assert set(pr["refs"]["1"]["sides"]) == {f"m{k}{s}" for k in range(1, 5) for s in "AB"}
