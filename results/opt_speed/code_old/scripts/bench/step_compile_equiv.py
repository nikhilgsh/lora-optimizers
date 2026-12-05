"""GPU equivalence of the static-step CUDA-graph optimizer step against the eager step, on the Nystrom
recipe's code path (tests/test_step_compile_static.RECIPE: kl-lowrank-polar-lora, one-sided, cw_merged_fro,
gram_ns, polar_express, nesterov, log_basic_diagnostics) on a tiny LoRA model, 40 steps with refreshes every 5
and diagnostics steps every 7 in between.

Prints per state layout: max relative difference of the factors and of the optimizer state against eager, the
same for a control (eager against eager with grads scaled by 1 + 1e-7: the run's own sensitivity), the number of
dynamo graphs, and the CUDA-graph skip counter (0 = every compiled step replayed a CUDA graph).

  python scripts/bench/step_compile_equiv.py [--mode reduce-overhead]
"""
import argparse
import os
import sys

import torch

from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
sys.path.insert(0, os.path.join(ROOT, "tests"))     # bootstrap: the tiny model and recipe live in the test module
import test_step_compile_static as T  # noqa: E402
import lora_playground.optim as om  # noqa: E402

om._emit_optim_diagnostics = lambda *a, **k: None


def run(m, o, t0, t1, eps=0.0, dev="cuda"):
    for t in range(t0, t1):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m.parameters():
            p.grad = (torch.randn(p.shape, generator=g) * (1 + eps)).to(dev)
        o.param_groups[0]["lr"] = 2e-2 * (1 - t / 80)
        o.step()


def build(state):
    torch.manual_seed(0)
    m, _ = T._build(lowrank_state=state)
    m = m.cuda()
    return m, T.LR(m, lr=2e-2, **{**T.RECIPE, "lowrank_state": state})


def rel(sA, sB, pref=None):
    r = {k: (sB[k] - sA[k]).abs().max().item() / max(sA[k].abs().max().item(), 1e-30) for k in sA
         if pref is None or k.startswith(pref)}
    k = max(r, key=r.get)
    return r[k], k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="reduce-overhead")
    ap.add_argument("--steps", type=int, default=40)
    a = ap.parse_args()
    from torch._dynamo.utils import counters
    for state in ("fp32", "compact"):
        torch._dynamo.reset()
        counters.clear()
        mE, oE = build(state); run(mE, oE, 0, a.steps)
        mP, oP = build(state); run(mP, oP, 0, a.steps, eps=1e-7)
        mC, oC = build(state)
        oC.enable_step_compile(mode=a.mode)
        run(mC, oC, 0, a.steps)
        torch.cuda.synchronize()
        sE, sP, sC = T._state(oE), T._state(oP), T._state(oC)
        fc, fck = rel(sE, sC, "p")
        sc, sck = rel(sE, sC)
        fp, _ = rel(sE, sP, "p")
        sp, spk = rel(sE, sP)
        hits_eq = bool(torch.equal(sE["hits"], sC["hits"]) and torch.equal(sE["msteps"], sC["msteps"]))
        print(f"[{state}] mode={a.mode} steps={a.steps} refreshes={int(oC.pair_state[0]['lrnref_A'])} "
              f"graphs={counters['stats']['unique_graphs']} cudagraph_skips={counters['inductor'].get('cudagraph_skips', 0)}")
        print(f"[{state}]   compiled vs eager: factors max rel {fc:.3g} ({fck}); state max rel {sc:.3g} ({sck}); "
              f"floor counters equal {hits_eq}")
        print(f"[{state}]   control (eager, grads*(1+1e-7)) vs eager: factors {fp:.3g}; state {sp:.3g} ({spk})")


if __name__ == "__main__":
    main()
