"""Optimizer-only step time on the Llama-3.2-1B LoRA pair shapes (r = 256), no model.

Builds the 112 (A, B) pairs of Llama-3.2-1B's all-linear LoRA directly on the GPU, feeds
random gradients, and times opt.step() with torch.cuda.synchronize. Isolates optimizer
cost from the forward/backward; a code-path/hotspot tool, not a production number (the
production number is the end-to-end H100 benchmark in slurm_pending/bench_lowrank_h100.sbatch).
"""
import argparse
import time

import torch
from torch import nn

from lora_playground.optim import build_optimizer

SHAPES = [(2048, 2048), (2048, 512), (2048, 512), (2048, 2048), (2048, 8192), (2048, 8192), (8192, 2048)]


class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class Model(nn.Module):
    def __init__(self, r, layers):
        super().__init__()
        self.mods = nn.ModuleList([Lora(di, do, r) for _ in range(layers) for di, do in SHAPES])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizer", default="kl-diag-polar-lora")
    ap.add_argument("--r", type=int, default=256)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--lowrank_rank", type=int, default=64)
    ap.add_argument("--lowrank_refresh_every", type=int, default=50)
    ap.add_argument("--lowrank_stagger", type=int, default=1)
    ap.add_argument("--lowrank_innovation", default="off")
    ap.add_argument("--lowrank_state", default="fp32")
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0)
    m = Model(a.r, a.layers).cuda()
    for p in m.parameters():
        nn.init.normal_(p, std=0.02)
    kw = {} if a.optimizer == "adamw" else dict(precond_method="gram_ns", cw_picard_iters=1)
    if a.optimizer == "kl-lowrank-polar-lora":
        kw.update(lowrank_rank=a.lowrank_rank, lowrank_oversample=64,
                  lowrank_refresh_every=a.lowrank_refresh_every, lowrank_stagger=a.lowrank_stagger,
                  lowrank_innovation=a.lowrank_innovation, lowrank_state=a.lowrank_state)
    opt = build_optimizer(m, a.optimizer, lr=1e-2, **kw)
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
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(a.steps):
                step()
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
        return
    t = []
    for _ in range(a.steps):
        t0 = time.perf_counter(); step(); torch.cuda.synchronize(); t.append(time.perf_counter() - t0)
    t = torch.tensor(t)
    print(f"{a.optimizer} k={a.lowrank_rank} refresh={a.lowrank_refresh_every} stagger={a.lowrank_stagger} innovation={a.lowrank_innovation} state={a.lowrank_state}: "
          f"median {t.median():.3f} s/step, mean {t.mean():.3f}, max {t.max():.3f} "
          f"(max includes a refresh when steps span one); peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
          f"persistent {torch.cuda.memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
