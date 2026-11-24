"""Fast optimizer-only step timing, PRODUCTION argv: no model load, no model compile, no data. Each arm is the
production command line of a timing cell (scripts/bench/recipe_vs_dimuon_timing.CELLS) plus extra flags, parsed by
train.py's parser and built by train.py's build_optimizer_from_args on a stand-in module with Llama-3.2-1B's 112
all-linear LoRA pairs at r = 256 (scripts/bench/optim_step_time.Model); the step is compiled as train.py compiles it
(enable_step_compile, same arguments). Random gradients (scale 1e-3) are written into the existing .grad tensors in
place (stacked-state views stay attached). GPU time of optimizer.step() by CUDA events, median over --steps after
--warmup; no periodic refresh falls in the window (production refresh every 200 steps).

The step's GPU work does not depend on the batch size or the gradient values (refresh aside), so one number per arm
stands for B1 and B16; validate against a full-model profile (scripts/bench/profile_recipe_vs_dimuon.py) once per
harness change.

  python scripts/bench/optim_step_fast.py \\
      --arm "rc=recipe_b16:--cw_fold_apply --cw_stacked_state" --arm "dm=dimuon_b16:--dimuon_stacked_state"
"""
import argparse
import json
import shlex
import sys
import time

import torch

from lora_playground import train as T
from scripts.bench.optim_step_time import Model
from scripts.bench.recipe_vs_dimuon_timing import CELLS, production_argv

FINAL = ["--optim_diagnostics_every", "1000", "--merged_step_every", "1000", "--step_compile",
         "--step_compile_mode", "reduce-overhead"]


def build(cell, extra):
    log = next(l for n, l, _, _ in CELLS if n == cell)
    argv, _ = production_argv(log)
    args = T.make_parser().parse_args(argv + FINAL + shlex.split(extra))
    tf32 = not args.no_tf32                     # train.py's device setup
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    eff, _ = T.resolve_effective_optimizer(args)
    torch.manual_seed(0)
    m = Model(args.lora_r, 16).cuda()
    for mod in m.mods:
        torch.nn.init.normal_(mod.lora_A["default"].weight, std=0.02)
        torch.nn.init.normal_(mod.lora_B["default"].weight, std=0.02)
    opt, _ = T.build_optimizer_from_args(args, m, eff, None, None)
    from lora_playground.step_compile import enable_step_compile, is_dimuon_ref
    mode = None if args.step_compile_mode == "default" else args.step_compile_mode
    enable_step_compile(opt, mode=mode, whole_step=is_dimuon_ref(opt),
                        stacked=bool(getattr(args, "dimuon_stacked_state", False)))
    return m, opt, eff


def time_arm(name, cell, extra, steps, warmup):
    t0 = time.perf_counter()
    m, opt, eff = build(cell, extra)
    ps = list(m.parameters())
    g = torch.Generator(device="cuda").manual_seed(0)
    grads = [torch.randn(p.shape, device="cuda", generator=g) * 1e-3 for p in ps]

    def fill():
        for p, gr in zip(ps, grads):
            if p.grad is None:
                p.grad = gr.clone()
            else:
                p.grad.copy_(gr)

    for _ in range(warmup):
        fill()
        opt.step()
    torch.cuda.synchronize()
    ms = []
    for _ in range(steps):
        fill()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        opt.step()
        e1.record()
        torch.cuda.synchronize()
        ms.append(e0.elapsed_time(e1))
    finite = all(torch.isfinite(p).all().item() for p in ps)
    ms = torch.tensor(ms)
    rec = {"arm": name, "cell": cell, "optimizer": eff, "extra": extra, "median_ms": round(ms.median().item(), 3),
           "min_ms": round(ms.min().item(), 3), "finite": finite, "wall_s": round(time.perf_counter() - t0, 1)}
    del opt, m
    torch.cuda.empty_cache()
    return rec


def handle(argv):
    """ml_utils.worker target (mu-worker serve --target scripts.bench.optim_step_fast:handle): one request = one
    CLI invocation of this script, in a warm process (torch, CUDA, Inductor caches already up). Pass
    `--reload lora_playground.<mods>` on the request to pick up edited optimizer code without a restart."""
    return {"records": main(argv)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help='"name=cell:extra flags"')
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--out", default=None, help="append JSON lines here")
    a = ap.parse_args(argv)
    recs = []
    print(f"# {torch.cuda.get_device_name()}", flush=True)
    for spec in a.arm:
        name, rest = spec.split("=", 1)
        cell, extra = rest.split(":", 1)
        rec = time_arm(name, cell, extra, a.steps, a.warmup)
        recs.append(rec)
        print(json.dumps(rec), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
    return recs


if __name__ == "__main__":
    main()
