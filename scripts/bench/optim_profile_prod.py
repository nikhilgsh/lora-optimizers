"""Optimizer-only step time + kernel breakdown on Llama-3.2-1B's LoRA shapes, PRODUCTION flags.

Each optimizer is built exactly as train.py builds it: the production argv is parsed by
train.py's own parser, and the keyword expressions of train.py's `build_optimizer(...)` call
are evaluated against those args (read from train.py's source with ast), so no flag is
retyped here. Random gradients on the 112 Llama-3.2-1B all-linear pairs (shapes from
scripts/bench/optim_step_time.py); no model forward/backward.

Usage (GPU): python scripts/bench/optim_profile_prod.py --arm k256 [--profile] [--steps 40]
Arms: adamw, dimuon, diag, k256 (argv strings copied from the v8 benchmark sbatch).
"""
import argparse
import ast
import inspect
import json
import time

import torch

from lora_playground import train as T
from lora_playground.optim import build_optimizer
from scripts.bench.optim_step_time import Model

CW = ("--lr 1e-2 --beta1 0.9 --curvature_beta 0.99 --precond_refresh_every 10 --precond_delta 1e-4 "
      "--polar_method polar_express --muon_ns_steps 8 --cw_picard_iters 1 --cw_nesterov "
      "--cw_metric_init 1e-12 --precond_method gram_ns --higham_iters 8")
ARMS = {
    "adamw": "--optimizer adamw --lr 1e-4",
    "dimuon": "--optimizer dimuon-lora --lr 1e-2",
    "diag": CW + " --optimizer kl-diag-polar-lora",
    "k256": CW + " --optimizer kl-lowrank-polar-lora --lowrank_oversample 64 --lowrank_refresh_every 200"
                 " --lowrank_rank 256 --lowrank_state compact",
}
COMMON = "--lora_r 256 --lora_alpha 256 --no-log_basic_diagnostics --optim_diagnostics_every 1000"


def build_kwargs(args):
    """Evaluate the keywords of train.py's build_optimizer(...) call against `args`."""
    tree = ast.parse(inspect.getsource(T))
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and getattr(n.func, "id", None) == "build_optimizer")
    ns = {"args": args, "effective_optimizer": args.optimizer, "dense_targets": None,
          "svd_rank": None, "svd_niter": None}
    return {k.arg: eval(compile(ast.Expression(k.value), "<train.py>", "eval"), ns)
            for k in call.keywords}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=12)
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    args = T.make_parser().parse_args((COMMON + " " + ARMS[a.arm]).split())
    torch.manual_seed(0)
    m = Model(256, 16).cuda()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.02)
    kw = build_kwargs(args)
    opt = build_optimizer(m, **kw)
    print(f"# arm={a.arm} type={type(opt).__name__} optimizer={args.optimizer}", flush=True)
    g = torch.Generator(device="cuda").manual_seed(0)
    grads = [torch.randn(p.shape, device="cuda", generator=g) * 1e-3 for p in m.parameters()]

    def step():
        for p, gr in zip(m.parameters(), grads):
            p.grad = gr.clone()
        opt.step()

    for _ in range(a.warmup):
        step()
    torch.cuda.synchronize()
    if a.profile:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(10):
                step()
            torch.cuda.synchronize()
        ka = prof.key_averages()
        n_kernels = sum(e.count for e in ka if e.device_type.name == "CUDA") / 10
        print(f"# kernel launches per step: {n_kernels:.0f}")
        print(ka.table(sort_by="cuda_time_total", row_limit=25))
        return
    t = []
    for _ in range(a.steps):
        t0 = time.perf_counter(); step(); torch.cuda.synchronize(); t.append(time.perf_counter() - t0)
    t = torch.tensor(t)
    print(json.dumps({"arm": a.arm, "median_s": round(t.median().item(), 4), "mean_s": round(t.mean().item(), 4),
                      "max_s": round(t.max().item(), 4),
                      "persistent_GiB": round(torch.cuda.memory_allocated() / 2**30, 3),
                      "peak_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 3)}))


if __name__ == "__main__":
    main()
