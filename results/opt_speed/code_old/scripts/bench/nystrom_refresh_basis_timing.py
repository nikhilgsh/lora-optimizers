"""Time one Nystrom refresh (LowRankCurvatureWhitenLoRA._lowrank_refresh, every pair due) at the
Llama-3.2-1B r256 LoRA shapes, refresh basis "eigh" (thin SVD through eigh(FᵀF)) vs "cholqr"
(Cholesky-QR of F), same optimizer state. The recipe's flags: k = 256, oversample 64, compact
state, precond one-sided, cw_merged_fro. Synthetic gradients (random, per-column scaled) fill the
sketch for a few steps first; the refresh cost depends on shapes, not on the values.

    python scripts/bench/nystrom_refresh_basis_timing.py --reps 3
"""
import argparse
import time

import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR

# Llama-3.2-1B, 16 layers: (d_in, d_out) of q, k, v, o, gate, up, down
SHAPES = [(2048, 2048), (2048, 512), (2048, 512), (2048, 2048), (2048, 8192), (2048, 8192), (8192, 2048)]


class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--r", type=int, default=256)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warm_steps", type=int, default=3)
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    m = nn.ModuleList([Lora(di, do, a.r) for _ in range(a.layers) for di, do in SHAPES]).to(dev)
    for p in m.parameters():
        nn.init.normal_(p, std=0.02)
    opt = LR(m, lr=0.12, betas=(0.9, 0.999), delta=1e-4, curvature_beta=0.99, ns_steps=8,
             polar_method="polar_express", cw_picard_iters=1, cw_nesterov=True, precond_method="gram_ns",
             higham_iters=8, kl_coupled=True, soap_v=False, diag_metric=True, use_polar=True,
             precond="one-sided", cw_merged_fro=True, lowrank_rank=256, lowrank_oversample=64,
             lowrank_refresh_every=10 ** 9, lowrank_state="compact")
    for t in range(a.warm_steps):
        for p in m.parameters():
            p.grad = torch.randn_like(p) * (1 + torch.arange(p.shape[-1], device=dev) % 7)
        opt.step()
    torch.cuda.synchronize()
    res = {}
    for basis in ["eigh", "cholqr"] * a.reps:
        opt.lowrank_refresh_basis = basis
        opt._lr_cache = {}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt._lowrank_refresh(force=True)
        torch.cuda.synchronize()
        res.setdefault(basis, []).append(time.perf_counter() - t0)
    print(torch.cuda.get_device_name(), f"{len(opt.pairs)} pairs")
    for b, ts in res.items():
        print(f"refresh basis={b:7s} s: " + " ".join(f"{x:.3f}" for x in ts) + f"   min {min(ts):.3f}")


if __name__ == "__main__":
    main()
