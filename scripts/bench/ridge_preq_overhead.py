"""Per-step overhead of lowrank_floor_ref="prequential" on Llama-3.2-1B LoRA shapes (16 layers x q/k/v/o/gate/up/down,
r = k = 256), fp32 LoRA factors, compact state: the window moments (_pq_observe, two applications of M_c0⁻¹ per pair
side), the first-window CV re-selection (_pq_select_cv, every step until the first refresh), and the refresh's Newton
step (_pq_select, amortized over lowrank_refresh_every). Timed with torch.cuda.synchronize, median of --reps.
Hardware-specific: quote numbers only for the GPU they were measured on.
Usage: python scripts/bench/ridge_preq_overhead.py [--layers 16] [--reps 10]
"""
import argparse
import json
import statistics
import time

import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR

SHAPES = {"q_proj": (2048, 2048), "k_proj": (2048, 512), "v_proj": (2048, 512), "o_proj": (2048, 2048),
          "gate_proj": (2048, 8192), "up_proj": (2048, 8192), "down_proj": (8192, 2048)}


class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


def timed(fn, reps):
    out = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append(time.perf_counter() - t)
    return statistics.median(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--r", type=int, default=256)
    ap.add_argument("--reps", type=int, default=10)
    a = ap.parse_args()
    dev = torch.device("cuda")
    m = nn.ModuleList([nn.ModuleDict({k: Lora(*v, a.r) for k, v in SHAPES.items()}) for _ in range(a.layers)]).to(dev)
    for p in m.parameters():
        nn.init.normal_(p, std=0.02)
    o = LR(m, lr=1e-2, kl_coupled=True, soap_v=False, diag_metric=True, use_polar=True, cw_nesterov=True,
           precond_method="gram_ns", cw_picard_iters=1, precond="one-sided", cw_merged_fro=True, lowrank_rank=a.r,
           lowrank_oversample=64, lowrank_refresh_every=200, lowrank_state="compact", lowrank_floor_ref="prequential")
    o._pq_fill()
    g = torch.Generator(device=dev).manual_seed(0)
    for p in m.parameters():
        p.grad = torch.randn(p.shape, generator=g, device=dev) * 1e-3
    # a refreshed-looking state: random orthonormal U, spread K, spread raw diagonal, refit at c
    for s in o._lr_store.values():
        n, d, k = s["Dw"].shape[0], s["Dw"].shape[1], s["K"].shape[1]
        U = torch.linalg.qr(torch.randn(n, d, k, generator=g, device=dev))[0]
        o._set_U(s, list(range(n)), U)
        s["K"].copy_(torch.logspace(-3, 2, k, device=dev).expand(n, k))
        s["Dw"].copy_(torch.logspace(-6, 0, d, device=dev).expand(n, d))
        s["Pc"].fill_(1e-4)
        s["nref"].fill_(1)
        o._lf_refit(s, list(range(n)))
    t_mom = timed(o._pq_observe, a.reps)
    for s in o._lr_store.values():
        s["Pn"].fill_(10.0)
    t_sel = timed(lambda: [o._pq_select(s, list(range(s["K"].shape[0])), 0) or s["Pn"].fill_(10.0)
                           for s in o._lr_store.values()], max(3, a.reps // 3))
    for s in o._lr_store.values():      # first window: fold sums + CV every step
        s["nref"].zero_()
    t_cv_obs = timed(o._pq_observe, a.reps)
    t_cv_sel = timed(o._pq_select_cv, a.reps)
    rec = dict(gpu=torch.cuda.get_device_name(), layers=a.layers, r=a.r, pairs=len(o.pairs),
               window_moments_s_per_step=t_mom, refresh_newton_s=t_sel,
               refresh_newton_s_per_step_at_200=t_sel / 200, first_window_obs_s=t_cv_obs,
               first_window_cv_select_s=t_cv_sel, peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
