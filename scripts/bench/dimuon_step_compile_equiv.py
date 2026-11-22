"""GPU spot check of the whole-step compiled Dimuon against the vendored eager step, at the production
adapter shapes (Llama-3.2-1B, all-linear, r=256: 16 blocks x 7 linears = 112 (A, B) pairs, 5 shape groups).

Two identical optimizers on identical fp32 factors receive the same random gradients for --steps steps
(linear lr decay from --lr); one is converted with enable_step_compile(whole_step=True, mode=--mode) after
its first (eager, momentum-creating) step. Reported:
  traj_rel   max over factors ||Δ_eager - Δ_compiled||_F / ||Δ_eager||_F, Δ = factor minus its start
  floor_rel  the same between the eager run and an eager run whose gradients are scaled by (1 + 2^-23)
  step_rel   one step from a shared state (state copied from the eager run), same statistic on the step
  step_floor the same between the eager step and an eager step with gradients scaled by (1 + 2^-23)
  ms         synced median optimizer.step() time of each arm over the steps after --warmup

  python scripts/bench/dimuon_step_compile_equiv.py --steps 30 --mode reduce-overhead
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch

from lora_playground.step_compile import enable_step_compile
from lora_playground.third_party.dimuon import Dimuon

HIDDEN, INTER, KV, LAYERS = 2048, 8192, 512, 16
LINEARS = [(HIDDEN, HIDDEN), (KV, HIDDEN), (KV, HIDDEN), (HIDDEN, HIDDEN),   # q k v o: (d_out, d_in)
           (INTER, HIDDEN), (INTER, HIDDEN), (HIDDEN, INTER)]                # gate up down


def make_params(r, seed, dev):
    g = torch.Generator(device=dev).manual_seed(seed)
    ps = []
    for _ in range(LAYERS):
        for d_out, d_in in LINEARS:
            ps.append(torch.nn.Parameter(torch.randn(r, d_in, generator=g, device=dev) / d_in ** 0.5))
            ps.append(torch.nn.Parameter(torch.randn(d_out, r, generator=g, device=dev) * 1e-3))
    return ps


def set_grads(ps, t, scale=1.0):
    g = torch.Generator(device=ps[0].device).manual_seed(10_000 + t)
    for p in ps:
        p.grad = torch.randn(p.shape, generator=g, device=p.device) * 1e-3 * scale


def timed_step(o):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    o.step()
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def rel(ref, other, p0):
    return max(((a.detach() - b.detach()).norm() / (a.detach() - q).norm().clamp_min(1e-30)).item()
               for a, b, q in zip(ref, other, p0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--r", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--mode", default="reduce-overhead")
    a = ap.parse_args()
    dev = torch.device("cuda")
    p0 = [p.detach().clone() for p in make_params(a.r, 0, dev)]
    arms = {}
    for name in ("eager", "compiled", "floor"):
        ps = make_params(a.r, 0, dev)
        arms[name] = (ps, Dimuon(ps, lr=a.lr), [])
    for t in range(a.steps):
        lr = a.lr * (1 - t / a.steps)
        for name, (ps, o, ms) in arms.items():
            set_grads(ps, t, (1 + 2.0 ** -23) if name == "floor" else 1.0)
            o.param_groups[0]["lr"] = lr
            ms.append(timed_step(o))
            if t == 0 and name == "compiled":
                enable_step_compile(o, mode=a.mode, whole_step=True)
    pE, pC, pF = (arms[k][0] for k in ("eager", "compiled", "floor"))
    traj = rel(pE, pC, p0)
    floor = rel(pE, pF, p0)
    # one step from a shared state: copy the eager arm's params and momenta into the compiled arm
    oE, oC = arms["eager"][1], arms["compiled"][1]
    with torch.no_grad():
        for a_, c_ in zip(pE, pC):
            c_.copy_(a_)
            oC.state[c_]["momentum"].copy_(oE.state[a_]["momentum"])
    # and the eager step's own one-step sensitivity: the floor arm gets the same state, grads x (1 + 2^-23)
    pF, oF = arms["floor"][0], arms["floor"][1]
    with torch.no_grad():
        for a_, f_ in zip(pE, pF):
            f_.copy_(a_)
            oF.state[f_]["momentum"].copy_(oE.state[a_]["momentum"])
    before = [p.detach().clone() for p in pE]
    for ps, o, sc in ((pE, oE, 1.0), (pC, oC, 1.0), (pF, oF, 1 + 2.0 ** -23)):
        set_grads(ps, a.steps, sc)
        o.param_groups[0]["lr"] = a.lr * 0.5
        o.step()
    torch.cuda.synchronize()

    def step_diff(other):
        return max(((e.detach() - b - (c.detach() - b)).norm() / (e.detach() - b).norm()).item()
                   for e, c, b in zip(pE, other, before))
    step_rel, step_floor = step_diff(pC), step_diff(pF)
    mom_eq = all(oC.state[c]["momentum"].dtype == oE.state[e]["momentum"].dtype for e, c in zip(pE, pC))
    msE = statistics.median(arms["eager"][2][a.warmup:]) * 1e3
    msC = statistics.median(arms["compiled"][2][a.warmup:]) * 1e3
    print(f"gpu={torch.cuda.get_device_name()} torch={torch.__version__} mode={a.mode} r={a.r} "
          f"factors={len(pE)} steps={a.steps}")
    print(f"traj_rel={traj:.3e} floor_rel={floor:.3e} step_rel={step_rel:.3e} step_floor={step_floor:.3e} "
          f"momentum_dtype_match={mom_eq}")
    print(f"eager_ms={msE:.2f} compiled_ms={msC:.2f} speedup={msE / msC:.2f}x")
    ok = step_rel <= max(2 * step_floor, 1e-4) and traj <= max(2 * floor, 1e-4) and mom_eq
    print("VERDICT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
