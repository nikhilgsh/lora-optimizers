"""CPU checks for the whole-step compiled Dimuon (step_compile.enable_step_compile(..., whole_step=True)).

The compiled step must reproduce the vendored eager `third_party.dimuon.Dimuon.step` on LoRA-shaped
factors (several shape groups, A and B orientations) over 32 steps of a decaying lr, to fp32
tolerance, trace as ONE graph (fullgraph=True) and not recompile as the lr moves. A factor whose
gradient and momentum are zero (the eager `if not live.any(): continue` branch) must stay put.
"""
import pytest
import torch

from lora_playground.step_compile import enable_step_compile
from lora_playground.third_party.dimuon import Dimuon

# (d_out, d_in) of the adapted linears; r = 4.  A: (r, d_in), B: (d_out, r).
LINEARS = [(16, 16), (16, 16), (8, 16), (8, 16), (32, 16), (16, 32)]
R = 4
STEPS = 32


def _params(seed):
    g = torch.Generator().manual_seed(seed)
    ps = []
    for d_out, d_in in LINEARS:
        ps.append(torch.nn.Parameter(torch.randn(R, d_in, generator=g) * 0.1))
        ps.append(torch.nn.Parameter(torch.randn(d_out, R, generator=g) * 0.1))
    return ps


def _run(opt, ps, t0, t1, dead=()):
    for t in range(t0, t1):
        g = torch.Generator().manual_seed(1000 + t)
        for i, p in enumerate(ps):
            p.grad = torch.zeros_like(p) if i in dead else torch.randn(p.shape, generator=g) * 1e-2
        opt.param_groups[0]["lr"] = 3e-3 * (1 - t / (2 * STEPS))
        opt.step()


def _rel(ref, other, p0):
    """max over factors of ||Δ_ref - Δ_other||_F / ||Δ_ref||_F, Δ = parameter minus its start p0."""
    return max(((a.detach() - b.detach()).norm() / (a.detach() - q).norm().clamp_min(1e-30)).item()
               for a, b, q in zip(ref, other, p0))


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_whole_step_matches_eager(backend):
    """Trajectory over STEPS steps. The step rounds to bf16 (stored momentum) and fp16 (Polar Express), so an
    fp32 last-bit difference from Inductor's fusion order can flip one rounding and then compounds; the bar is
    therefore the eager step's own sensitivity: the same 32 steps with every gradient scaled by (1 + 2^-23)."""
    from torch._dynamo.utils import counters
    torch._dynamo.reset()
    pE, pC = _params(0), _params(0)
    oE, oC = Dimuon(pE, lr=3e-3), Dimuon(pC, lr=3e-3)
    dead = {len(pE) - 1}         # one factor with zero grad from step 1: zero momentum, never live
    _run(oE, pE, 0, 1, dead)
    _run(oC, pC, 0, 1, dead)     # first step (momentum creation) is the eager step in both
    enable_step_compile(oC, backend=backend, fullgraph=True, whole_step=True)
    assert oC._step_compile_whole
    counters.clear()
    _run(oE, pE, 1, 4, dead)
    _run(oC, pC, 1, 4, dead)
    graphs = counters["stats"]["unique_graphs"]
    assert graphs <= 2, graphs   # one graph (+ at most one automatic-dynamic regraph)
    _run(oE, pE, 4, STEPS, dead)
    _run(oC, pC, 4, STEPS, dead)
    assert counters["stats"]["unique_graphs"] == graphs, "recompiled as the lr moved"
    p0 = _params(0)
    for i in dead:
        assert torch.equal(pC[i].detach(), p0[i]) and torch.equal(pE[i].detach(), p0[i])
    live = [i for i in range(len(p0)) if i not in dead]
    rel = _rel([pE[i] for i in live], [pC[i] for i in live], [p0[i] for i in live])
    # eager sensitivity floor: grads scaled by (1 + 2^-23)
    pF = _params(0)
    oF = Dimuon(pF, lr=3e-3)
    for t in range(STEPS):
        g = torch.Generator().manual_seed(1000 + t)
        for i, p in enumerate(pF):
            p.grad = torch.zeros_like(p) if i in dead else torch.randn(p.shape, generator=g) * 1e-2 * (1 + 2.0 ** -23)
        oF.param_groups[0]["lr"] = 3e-3 * (1 - t / (2 * STEPS))
        oF.step()
    floor = _rel([pE[i] for i in live], [pF[i] for i in live], [p0[i] for i in live])
    print(f"[{backend}] max rel diff of the {STEPS}-step cumulative update: {rel:.3e} (eager 1-ulp floor {floor:.3e})")
    # The compiled step reduces ‖d‖ from the polar factor (‖d‖² = Σ polar² L² R²) instead of from a stored d, so
    # even the aot_eager trace differs from the vendored eager step in summation order: fp32 rounding, not bitwise.
    assert rel <= max(2 * floor, 1e-4), (rel, floor)
    for a, b in zip(pE, pC):
        assert oC.state[b]["momentum"].dtype == oE.state[a]["momentum"].dtype == torch.bfloat16


def test_whole_step_single_step_fp32_close():
    """From one shared state, one compiled (Inductor) step equals one eager step to fp32 rounding."""
    pE, pC = _params(0), _params(0)
    oE, oC = Dimuon(pE, lr=3e-3), Dimuon(pC, lr=3e-3)
    _run(oE, pE, 0, 5)
    _run(oC, pC, 0, 5)
    enable_step_compile(oC, backend="inductor", whole_step=True)
    bE, bC = [p.detach().clone() for p in pE], [p.detach().clone() for p in pC]
    _run(oE, pE, 5, 6)
    _run(oC, pC, 5, 6)
    rel = max(((a.detach() - x - (b.detach() - y)).norm() / (a.detach() - x).norm()).item()
              for a, b, x, y in zip(pE, pC, bE, bC))
    print(f"single-step max rel diff: {rel:.3e}")
    assert rel < 1e-4, rel


def test_whole_step_rejected_for_other_optimizers():
    p = torch.nn.Parameter(torch.zeros(2, 2))
    with pytest.raises(TypeError):
        enable_step_compile(torch.optim.SGD([p], lr=0.1), whole_step=True)


@pytest.mark.parametrize("msign", ["vendored", "gram"])
def test_stacked_state_bitwise_and_views(msign):
    """stacked=True (parameters, grads, momenta as views into one buffer per shape group): the same trajectory as
    the unstacked whole step, bitwise, with zero_grad(set_to_none=True) between steps as the trainer calls it and
    gradients written by in-place accumulation into the views; and a replaced momentum (Optimizer.load_state_dict
    replaces state tensors) is re-attached by copy, not read stale."""
    from lora_playground.dimuon_gram import DimuonGramMsign
    torch._dynamo.reset()
    mk = (lambda ps: Dimuon(ps, lr=3e-3)) if msign == "vendored" else \
        (lambda ps: DimuonGramMsign(ps, lr=3e-3, ns_steps=8, msign_precision="fp32"))
    pU, pS = _params(0), _params(0)
    oU, oS = mk(pU), mk(pS)
    enable_step_compile(oU, backend="aot_eager", fullgraph=True, whole_step=True)
    enable_step_compile(oS, backend="aot_eager", fullgraph=True, whole_step=True, stacked=True)
    for t in range(8):
        g = torch.Generator().manual_seed(1000 + t)
        grads = [torch.randn(p.shape, generator=g) * 1e-2 for p in pU]
        for o, ps in ((oU, pU), (oS, pS)):
            o.zero_grad(set_to_none=True)
            for p, gr in zip(ps, grads):
                if p.grad is None:
                    p.grad = gr.clone()
                else:
                    p.grad.add_(gr)                      # autograd's in-place accumulation into the view
            o.step()
        if t == 4:                                       # a state reload replaces the momentum tensors
            sd = oS.state_dict()
            oS.load_state_dict(sd)
    for a, b in zip(pU, pS):
        assert torch.equal(a, b)


@pytest.mark.parametrize("fused", [True, "v2", "v2+norm_h2+restart_h2"])
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_fused_step_matches_stacked(backend, fused):
    """fused=True (kernels/dimuon_fused.py torch paths on CPU: carried conditioner energies, one msign call over every
    shape group, ‖d‖ from r x r quantities, the update applied by the output op) against the stacked whole step at
    msign_precision fp16k: the same trajectory to the eager 1-ulp sensitivity, over STEPS steps, with a state reload
    (replaced momenta, energies re-formed) halfway.
    fused="v2" rounds at different points (X = fp16(κ inner) once, r-space restart, fp16 output factor), so it is
    not the stacked fp16k arithmetic: it must instead be as close to the stacked step at fp32 msign as the stacked
    fp16k step is (within 25%)."""
    from lora_playground.dimuon_gram import DimuonGramMsign
    torch._dynamo.reset()
    mk = lambda ps, prec="fp16k": DimuonGramMsign(ps, lr=3e-3, ns_steps=8, msign_precision=prec)   # noqa: E731
    pS, pF, pE, pR = _params(0), _params(0), _params(0), _params(0)
    oS, oF, oE, oR = mk(pS), mk(pF), mk(pE), mk(pR, "fp32")
    enable_step_compile(oS, backend=backend, fullgraph=True, whole_step=True, stacked=True)
    enable_step_compile(oR, backend=backend, fullgraph=True, whole_step=True, stacked=True)
    enable_step_compile(oF, backend=backend, fullgraph=True, whole_step=True, stacked=True, fused=fused)
    assert oF._step_compile_fused

    def run(o, ps, t, scale=1.0):
        g = torch.Generator().manual_seed(1000 + t)
        grads = [torch.randn(p.shape, generator=g) * 1e-2 * scale for p in ps]
        o.zero_grad(set_to_none=True)
        for p, gr in zip(ps, grads):
            if p.grad is None:
                p.grad = gr.clone()
            else:
                p.grad.add_(gr)
        o.param_groups[0]["lr"] = 3e-3 * (1 - t / (2 * STEPS))
        o.step()
    for t in range(STEPS):
        run(oS, pS, t)
        run(oF, pF, t)
        run(oE, pE, t, 1 + 2.0 ** -23)
        if str(fused).startswith("v2"):
            run(oR, pR, t)
        if t == STEPS // 2:
            oF.load_state_dict(oF.state_dict())
    p0 = _params(0)
    rel = _rel(pS, pF, p0)
    floor = _rel(pS, pE, p0)
    print(f"[{backend} {fused}] fused vs stacked: {rel:.3e} (1-ulp floor {floor:.3e})")
    if str(fused).startswith("v2"):     # +norm_h2: update_norm's Q W by bmm_h2's torch reference on CPU
        to32, s_to32 = _rel(pR, pF, p0), _rel(pR, pS, p0)
        print(f"  vs fp32 msign: v2 {to32:.3e}, stacked fp16k {s_to32:.3e}")
        assert to32 <= 1.25 * s_to32, (to32, s_to32)
    else:
        assert rel <= max(2 * floor, 1e-4), (rel, floor)
    for a, b in zip(pS, pF):
        assert oF.state[b]["momentum"].dtype == torch.bfloat16


def test_fused_rejects_unsupported():
    from lora_playground.dimuon_gram import DimuonGramMsign
    ps = _params(0)
    with pytest.raises(ValueError):
        enable_step_compile(DimuonGramMsign(ps, lr=3e-3, ns_steps=8, msign_precision="fp32"), whole_step=True,
                            stacked=True, fused=True)
    with pytest.raises(ValueError):
        enable_step_compile(DimuonGramMsign(_params(0), lr=3e-3, ns_steps=8, msign_precision="fp16k"),
                            whole_step=True, fused=True)


def test_cuda_graph_needs_stacked_state():
    """--optim_cuda_graph replays a graph recorded on fixed addresses: without the stacked buffers the grads are
    fresh tensors each step, so it is refused rather than replaying stale ones."""
    with pytest.raises(ValueError):
        enable_step_compile(Dimuon(_params(0), lr=3e-3), whole_step=True, cuda_graph=True)


def test_fused_arg_h2_parts():
    """--dimuon_fused_h2 reaches enable_step_compile as "v2+<parts>" (v2 only, known parts only)."""
    from types import SimpleNamespace as NS
    from lora_playground.step_compile import _fused_split, fused_arg
    a = NS(dimuon_fused_step=True, dimuon_fused_v2=True, dimuon_fused_h2="norm_h2, restart_h2")
    assert fused_arg(a) == "v2+restart_h2+norm_h2"
    assert _fused_split(fused_arg(a)) == ("v2", frozenset({"restart_h2", "norm_h2"}))
    assert fused_arg(NS(dimuon_fused_step=True, dimuon_fused_v2=True, dimuon_fused_h2="")) == "v2"
    assert _fused_split(True) == (True, frozenset())
    with pytest.raises(ValueError, match="dimuon_fused_v2"):
        fused_arg(NS(dimuon_fused_step=True, dimuon_fused_v2=False, dimuon_fused_h2="norm_h2"))
    with pytest.raises(ValueError, match="unknown"):
        fused_arg(NS(dimuon_fused_step=True, dimuon_fused_v2=True, dimuon_fused_h2="nope"))
