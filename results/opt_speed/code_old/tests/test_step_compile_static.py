"""Static-step compiled optimizer step (CurvatureWhitenLoRA.enable_step_compile(static_step=True);
the CUDA-graph modes turn it on), on the Nystrom recipe's code path: LowRankCurvatureWhitenLoRA
(kl-lowrank-polar-lora) with precond one-sided, cw_merged_fro, gram_ns, polar_express, nesterov,
log_basic_diagnostics. CPU, backend aot_eager (the traced graph run by eager kernels): this checks the
trace and the eager/graph interleaving, not Inductor's codegen or the CUDA graph (GPU:
scripts/bench/step_compile_equiv.py).

1. Over 40 steps with refreshes (every 5) and diagnostics steps (every 7) in between, the
   compiled run's factors, optimizer state and merged-rule counters match the eager run.
2. One graph for the whole run: no recompile across the counter, the lr schedule, refreshes,
   or the eager diagnostics steps.
3. Diagnostics steps run the eager body (their records are emitted) and normal steps the graph.
4. Unsupported configs are refused.
"""
import pytest
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR

RECIPE = dict(betas=(0.9, 0.999), delta=1e-4, curvature_beta=0.99, ns_steps=8,
              polar_method="polar_express", cw_picard_iters=1, cw_nesterov=True,
              precond_method="gram_ns", higham_iters=8, kl_coupled=True, soap_v=False,
              diag_metric=True, use_polar=True, precond="one-sided", cw_merged_fro=True,
              log_basic_diagnostics=True, diagnostics_every=7,
              lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=5)


class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = Lora(24, 20, 4)
        self.l2 = Lora(24, 20, 4)       # same shape group as l1 (batched)
        self.l3 = Lora(20, 32, 4)


def _build(**kw):
    torch.manual_seed(0)
    m = Tiny()
    for name, p in m.named_parameters():
        nn.init.normal_(p, std=0.3 if "lora_A" in name else 0.05)
    return m, LR(m, lr=2e-2, **{**RECIPE, **kw})


def _run(m, opt, t0, t1, T=40):
    for t in range(t0, t1):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        opt.param_groups[0]["lr"] = 2e-2 * (1 - t / (2 * T))        # linear schedule
        opt.step()


def _state(opt):
    out = {f"p{j}": p.detach().clone() for j, (A, B) in enumerate(opt.pairs) for p in (A, B)}
    for i, st in opt.pair_state.items():
        for k, v in st.items():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                out[f"s{i}.{k}"] = v.detach().float().clone()
    out["hits"] = opt.merged_fro_floor_hits.clone()
    out["msteps"] = opt.merged_fro_steps.clone()
    return out


@pytest.mark.parametrize("state", ["fp32", "compact"])
def test_static_step_matches_eager_and_never_recompiles(state, monkeypatch):
    from torch._dynamo.utils import counters
    import lora_playground.optim as om
    emitted = []
    monkeypatch.setattr(om, "_emit_optim_diagnostics", lambda step, recs: emitted.append((step, len(recs))))
    T = 40
    mE, oE = _build(lowrank_state=state)
    _run(mE, oE, 0, T)
    eager_emits = list(emitted)
    emitted.clear()

    torch._dynamo.reset()
    mC, oC = _build(lowrank_state=state)
    oC.enable_step_compile(backend="aot_eager", fullgraph=True, static_step=True)
    calls = {"graph": 0}
    inner = oC._step_compiled
    def counted(*a):
        calls["graph"] += 1
        return inner(*a)
    oC._step_compiled = counted
    counters.clear()
    _run(mC, oC, 0, T)
    assert counters["stats"]["unique_graphs"] == 1, counters["stats"]
    assert emitted == eager_emits and len(emitted) == T // 7
    # step 1 eager warm-up + the diagnostics steps eager; every other step the graph
    assert calls["graph"] == T - 1 - T // 7
    assert int(oC.pair_state[0]["lrnref_A"]) == int(oE.pair_state[0]["lrnref_A"]) == T // 5
    sE, sC = _state(oE), _state(oC)
    rel = {k: (sC[k] - sE[k]).abs().max().item() / max(sE[k].abs().max().item(), 1e-30) for k in sE}
    worst = max(rel.values())
    worst_p = max(v for k, v in rel.items() if k.startswith("p"))
    print(f"[{state}] max rel diff: state {worst:.3g} ({max(rel, key=rel.get)}), factors {worst_p:.3g}")
    # fp32 state: agreement at fp32 rounding, every state tensor. compact: the bf16 sketch / int8 U
    # turn a last-bit difference into a full bf16 / int8 step, which the refresh's eigh carries into
    # U (sign flips of eigenvectors show as a relative Ny difference of 2, with the metric
    # U (K - I) U^T unchanged). The eager run's OWN sensitivity is the bar: eager against eager with
    # the gradients scaled by (1 + 1e-7) moves the factors by 7.4e-5 relative over these 40 steps;
    # the compiled run moves them by the same amount.
    if state == "fp32":
        assert worst < 1e-4, worst
    else:
        assert worst_p < 5e-4, worst_p
    torch.testing.assert_close(sC["hits"], sE["hits"])
    torch.testing.assert_close(sC["msteps"], sE["msteps"])


def test_static_step_refuses_counter_dependent_configs():
    _, o = _build(cw_nesterov=False)
    with pytest.raises(ValueError, match="cw_nesterov"):
        o.enable_step_compile(backend="aot_eager", static_step=True)
    _, o = _build()
    o.enable_step_compile(backend="aot_eager")                # non-static compiled: unchanged contract
    assert not o._static_step
