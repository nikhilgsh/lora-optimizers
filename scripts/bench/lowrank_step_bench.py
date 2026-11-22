"""optimizer.step() cost of the Nystrom recipe (kl-lowrank-polar-lora, one-sided, merged Frobenius)
on the real Llama-3.2-1B LoRA shapes, isolated from the model: the optimizer is built from the
PRODUCTION argv (the `config` event of the production log, parsed by train.make_parser and
built by train.build_optimizer_from_args, `--compile` -> enable_kernel_compile as in train.py),
on a module holding only the 112 LoRA pairs (fp32, as PEFT's autocast adapters are), with
synthetic gradients.

  python scripts/bench/lowrank_step_bench.py time  --steps 60            # synced median ms/step
  python scripts/bench/lowrank_step_bench.py prof  --out <file>          # kernel count + per-source table
  python scripts/bench/lowrank_step_bench.py dump  --steps 30 --out x.pt # final factors (equivalence)

Steps <= 5 are warmup (kernel compile / autotune) and never timed. No diagnostics step
(multiple of --optim_diagnostics_every) and no refresh step (multiple of 200) is reached
unless --steps says so.
"""
from __future__ import annotations

import argparse
import json
import shlex
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

from ml_utils.rootdir import setup_root

ROOT = Path(setup_root(__file__))
PROD_LOG = "logs/mfro_lowrank_lin0_onesided_k256_llama32_openmath_r256_b16/run_info/logs/log_0.out"
# Llama-3.2-1B: hidden 2048, 8 kv heads x 64, intermediate 8192, 16 layers; PEFT all-linear order
LLAMA32_1B = [("q", 2048, 2048), ("k", 2048, 512), ("v", 2048, 512), ("o", 2048, 2048),
              ("gate", 2048, 8192), ("up", 2048, 8192), ("down", 8192, 2048)]


class _Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


def production_argv(log_path: Path):
    for line in log_path.read_text().splitlines():
        if line.startswith("{") and '"event": "config"' in line:
            toks = shlex.split(json.loads(line)["command"])
            return toks[1:]
    raise RuntimeError(f"no config event in {log_path}")


def build(device, n_layers=16, seed=0, log=PROD_LOG, extra=(), scale=1, kernel_compile=True):
    sys.path.insert(0, str(ROOT))   # bootstrap: train_lora's package from this checkout, not an install
    from lora_playground.train import build_optimizer_from_args, make_parser
    argv = production_argv(Path(log) if Path(log).is_absolute() else ROOT / log) + list(extra)
    args = make_parser().parse_args(argv)
    if str(device).startswith("cuda") and not args.no_tf32:     # train.py's device setup
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    m = nn.Module()
    r = args.lora_r
    for layer in range(n_layers):
        for name, d_in, d_out in LLAMA32_1B:
            d_in, d_out = d_in // scale, d_out // scale
            mod = _Lora(d_in, d_out, r)
            nn.init.normal_(mod.lora_A["default"].weight, std=d_in ** -0.5)
            nn.init.normal_(mod.lora_B["default"].weight, std=1e-3)
            m.add_module(f"l{layer}_{name}", mod)
    m = m.to(device)
    if args.compile and kernel_compile:
        from lora_playground.optim import enable_kernel_compile
        enable_kernel_compile()
    opt, _ = build_optimizer_from_args(args, m, args.optimizer, None, None)
    return m, opt, args


def _instrument(opt):
    """Profile attribution without touching the optimizer source: wrap the step's helpers
    (methods on the instance, module functions in lora_playground.optim) in record_function
    ranges named src:<helper>. Torch's with_stack frames are empty in this build."""
    import functools
    import lora_playground.optim as om
    from torch.profiler import record_function

    def wrap(fn, name):
        @functools.wraps(fn)
        def w(*a, **k):
            with record_function("src:" + name):
                return fn(*a, **k)
        return w
    for name in ("_smax_warm", "_polar_ns_guarded", "_polar_poly_batched", "_lowrank_isqrt", "_lowrank_observe",
                 "_lowrank_group", "_rdinv", "_U", "_G", "_lowrank_refresh", "_innovation", "_small_side_sides",
                 "_split_direction_op", "_direction_op", "_lowrank_gram", "_cw_writeback", "_cw_gather",
                 "_polar_pair"):
        if hasattr(opt, name):
            setattr(opt, name, wrap(getattr(opt, name), name))
    for name in ("merged_fro_step", "_polar_express_gram_batched", "_polar_express_gram_multi"):
        if hasattr(om, name):
            setattr(om, name, wrap(getattr(om, name), name))


def set_grads(m, step, device):
    g = torch.Generator(device=device).manual_seed(12345 + step)
    for p in m.parameters():
        p.grad = 1e-3 * torch.randn(p.shape, generator=g, device=device)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["time", "prof", "dump"])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument("--log", default=PROD_LOG, help="production log holding the config event")
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--scale", type=int, default=1, help="divide every LoRA width d_in, d_out by this")
    ap.add_argument("--no_kernel_compile", action="store_true", help="skip enable_kernel_compile (CPU runs)")
    ap.add_argument("--extra", default="", help="extra train.py flags appended to the production argv")
    a = ap.parse_args()
    m, opt, args = build(a.device, n_layers=a.layers, log=a.log, extra=shlex.split(a.extra), scale=a.scale,
                         kernel_compile=not a.no_kernel_compile)
    traj = []
    times = []
    prof_step = a.steps
    if a.mode == "prof":
        _instrument(opt)
    for t in range(1, a.steps + 1):
        set_grads(m, t, a.device)
        sync()
        t0 = time.perf_counter()
        if a.mode == "prof" and t == prof_step:
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True) as prof:
                opt.step()
                sync()
        else:
            opt.step()
        sync()
        if a.mode == "dump":
            traj.append(torch.cat([p.detach().flatten().cpu() for p in m.parameters()]))
        if t > 5:
            times.append(time.perf_counter() - t0)
    print(json.dumps({"mode": a.mode, "steps": a.steps,
                      "optim_ms_median": 1e3 * statistics.median(times),
                      "optim_ms_min": 1e3 * min(times), "n_timed": len(times),
                      "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"}))
    if a.mode == "prof":
        # kernels = device-side events launched by a CPU op (user annotations carry none)
        by_src, n_kernels, gpu_us = {}, 0, 0.0
        for e in prof.events():
            if not e.kernels:
                continue
            p_, src = e, None
            while p_ is not None and src is None:          # innermost "src:" range (see _instrument)
                src = p_.name[4:] if p_.name.startswith("src:") else None
                p_ = p_.cpu_parent
            src = src or "_cw_apply_grouped body (stack / EMA / write-back)"
            k = len(e.kernels)
            t = sum(kk.duration for kk in e.kernels)
            n_kernels += k
            gpu_us += t
            row = by_src.setdefault(src, [0, 0.0])
            row[0] += k
            row[1] += t
        print(json.dumps({"n_kernels": n_kernels, "gpu_ms": gpu_us / 1e3}))
        with open(a.out, "w") as f:
            f.write(f"kernels {n_kernels}  gpu_ms {gpu_us / 1e3:.2f}\n")
            f.write(prof.key_averages().table(sort_by="cuda_time_total", row_limit=40))
            f.write("\n\n===== kernels by innermost lora_playground source line =====\n")
            for src, (k, t) in sorted(by_src.items(), key=lambda kv: -kv[1][1]):
                f.write(f"{k:6d} {t / 1e3:9.3f} ms  {src}\n")
    if a.mode == "dump":
        state = {f"{i}/{k}": v.detach().cpu().clone() for i, st in opt.pair_state.items()
                 for k, v in st.items() if torch.is_tensor(v)}
        torch.save({"traj": torch.stack(traj), "state": state}, a.out)


if __name__ == "__main__":
    main()
