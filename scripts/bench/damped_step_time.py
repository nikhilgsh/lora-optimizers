"""Optimizer-only timing of --damped_placement against polon, PRODUCTION argv (A0's command, results/polon_ablate/
run0.out), eager step as production runs it (no --step_compile): Llama-3.2-1B's 112 all-linear LoRA pairs at r = 256
on a stand-in module (scripts/bench/optim_step_time.Model), structured random gradients.

Per arm: GPU time of optimizer.step() (CUDA events, median over --steps) with the damping ACTIVE (after a forced
refresh + damped sync), and the synchronized wall of one forced refresh and of the damped sync that follows it (the
per-refresh cost; production refreshes every 200 steps). Prints one JSON line per arm and a DAMPED_TIMING_OK line.

  python scripts/bench/damped_step_time.py --steps 30
"""
import argparse
import json
import shlex
import statistics
import time

import torch

from lora_playground import train as T
from scripts.bench.optim_step_time import Model

A0 = ("--model_name meta-llama/Llama-3.2-1B --max_seq_length 2048 --device cuda --bf16 --batch_size 4 "
      "--grad_accum_steps 4 --max_steps 9000 --seed 0 --lora_r 256 --lora_alpha 256 --optimizer kl-lowrank-polar-lora "
      "--log_basic_diagnostics --optim_diagnostics_every 100 --lr 1.2e-1 --lr_scheduler_type linear --warmup_steps 0 "
      "--beta1 0.9 --curvature_beta 0.99 --precond_refresh_every 10 --precond_delta 1e-4 --polar_method polar_express "
      "--muon_ns_steps 8 --cw_picard_iters 1 --cw_nesterov --cw_metric_init 1e-12 --precond_method gram_ns "
      "--higham_iters 8 --lowrank_rank 256 --lowrank_oversample 64 --lowrank_refresh_every 200 "
      "--no-lowrank_live_spectrum --lowrank_stagger 1 --lowrank_innovation off --lowrank_state compact "
      "--no-lowrank_refresh_warmup --no-cw_center_stats --cw_merged_fro --precond one-sided --cw_rside_switch_frac none "
      "--cw_rside_estimator none --cw_rside_direction none --cw_rside_switch_kind both --cw_rside_ramp_steps 0 "
      "--optim_diagnostics_every 100000")
ARMS = {"polon": "", "raw": "--damped_placement raw", "whitened": "--damped_placement whitened"}


def run(name, extra, steps, warmup):
    args = T.make_parser().parse_args(shlex.split(A0 + " " + extra))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = not args.no_tf32
    torch.set_float32_matmul_precision("high" if not args.no_tf32 else "highest")
    eff, _ = T.resolve_effective_optimizer(args)
    torch.manual_seed(0)
    m = Model(args.lora_r, 16).cuda()
    for mod in m.mods:
        torch.nn.init.normal_(mod.lora_A["default"].weight, std=0.02)
        torch.nn.init.normal_(mod.lora_B["default"].weight, std=0.02)
    opt, _ = T.build_optimizer_from_args(args, m, eff, None, None)
    if getattr(opt, "_dmp_on", False):
        opt.damped_lr_sum = 0.12 * 9000 / 2
    ps = list(m.parameters())
    g = torch.Generator(device="cuda").manual_seed(0)
    basis = [(torch.randn(p.shape[0], 32, device="cuda", generator=g),
              torch.randn(32, p.shape[1], device="cuda", generator=g)) for p in ps]
    scales = torch.arange(1, 33, device="cuda", dtype=torch.float32) ** -1.0

    def fill():
        for p, (L, R) in zip(ps, basis):
            c = torch.randn(32, device="cuda", generator=g) * scales
            gr = (L * c) @ R * (1e-3 / 32 ** 0.5) + 0.05e-3 * torch.randn(p.shape, device="cuda", generator=g)
            if p.grad is None:
                p.grad = gr
            else:
                p.grad.copy_(gr)
        if getattr(opt, "_dmp_on", False):
            opt.damped_observe_tokens(23456.0)

    for _ in range(warmup):
        fill()
        opt.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    opt._lowrank_refresh(force=True)
    torch.cuda.synchronize()
    t_ref = time.perf_counter() - t0
    t_sync = 0.0
    if getattr(opt, "_dmp_on", False):
        t0 = time.perf_counter()
        opt._dmp_sync()
        torch.cuda.synchronize()
        t_sync = time.perf_counter() - t0
        assert any(opt._dmp_active.values()), "damping did not activate"
        opt.damped_pop_log()
    opt._lr_cache = {}
    ms = []
    for _ in range(steps):
        fill()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        opt.step()
        e1.record()
        torch.cuda.synchronize()
        ms.append(e0.elapsed_time(e1))
    out = {"arm": name, "step_ms_median": statistics.median(ms), "step_ms_min": min(ms),
           "refresh_s": t_ref, "damped_sync_s": t_sync, "gpu": torch.cuda.get_device_name()}
    print(json.dumps(out), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--arms", default="polon,raw,whitened")
    a = ap.parse_args()
    res = {n: run(n, ARMS[n], a.steps, a.warmup) for n in a.arms.split(",")}
    base = res.get("polon")
    if base:
        for n, r in res.items():
            print(f"{n}: step {r['step_ms_median']:.1f} ms ({r['step_ms_median'] - base['step_ms_median']:+.1f} vs polon), "
                  f"refresh {r['refresh_s']:.2f} s + damped sync {r['damped_sync_s']:.2f} s "
                  f"(amortized over 200 steps: {1e3 * r['damped_sync_s'] / 200:.1f} ms/step)")
    print("DAMPED_TIMING_OK")


if __name__ == "__main__":
    main()
