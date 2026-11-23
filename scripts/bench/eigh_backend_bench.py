"""Batched symmetric eigh at the Nystrom refresh's shapes (n x 320 x 320 fp32, n = 32 / 16): default cuSOLVER
(batched Jacobi syevj) vs MAGMA vs a per-matrix loop vs fp32 CPU, on matrices shaped like the refresh's Kfull
(I + PSD low-rank of rank k, plus a residual diagonal), and on the refresh's real Kfull if --dump is given.

  python scripts/bench/eigh_backend_bench.py
"""
from __future__ import annotations

import time

import torch


def kfull_like(n, ell=320, k=256, seed=0, dev="cuda"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    Q = torch.linalg.qr(torch.randn(n, ell, ell, generator=g))[0]
    lam = torch.cat([10 ** (3 * torch.rand(n, k, generator=g)), 0.5 + torch.rand(n, ell - k, generator=g)], 1)
    return ((Q * lam.unsqueeze(1)) @ Q.transpose(-2, -1)).to(dev)


def timeit(fn, reps=3):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return min(ts) * 1e3


def main():
    for n in (32, 16):
        K = kfull_like(n)
        ref = torch.linalg.eigvalsh(K.double().cpu())
        rows = {}
        torch.backends.cuda.preferred_linalg_library("cusolver")
        rows["cusolver default (batched syevj)"] = timeit(lambda: torch.linalg.eigh(K))
        rows["cusolver per-matrix loop"] = timeit(lambda: [torch.linalg.eigh(K[i]) for i in range(n)])
        torch.backends.cuda.preferred_linalg_library("magma")
        rows["magma batched"] = timeit(lambda: torch.linalg.eigh(K))
        torch.backends.cuda.preferred_linalg_library("default")
        Kc = K.cpu()
        rows["cpu fp32 (LAPACK, all threads)"] = timeit(lambda: torch.linalg.eigh(Kc))
        for lib in ("cusolver", "magma"):
            torch.backends.cuda.preferred_linalg_library(lib)
            w = torch.linalg.eigvalsh(K).double().cpu()
            print(f"n={n} {lib} max rel eig err vs fp64 {((w - ref).abs() / ref.abs()).max():.2e}")
        torch.backends.cuda.preferred_linalg_library("default")
        for name, ms in rows.items():
            print(f"n={n:3d} {name:36s} {ms:8.1f} ms")


if __name__ == "__main__":
    main()
