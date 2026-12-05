"""Variants of saved LoRA adapters for the curvature tests of sstar_rank_invariance.md §9.

For each matrix with merged adapter BA = U diag(s) V^T (rank r):
  twin   same singular values s, Haar-random U, V            (keeps size and spread, drops the learned directions)
  keep   top-K singular directions kept, the rest random      (K = 4)
  strip  top-K singular directions removed, the rest as trained
Inputs: PEFT-free factor files {name}.A / {name}.B (see e16_increments/factors). Outputs alongside, in twins/.
Usage: python scripts/analysis/make_twins.py <factors_dir> <out_dir> r16_step2000 [r256_step4000 ...]
"""
import os
import sys

import torch
from safetensors.torch import load_file, save_file

K = 4


def haar(n, r, g):
    q, R = torch.linalg.qr(torch.randn(n, r, generator=g, dtype=torch.float64))
    return q * torch.sign(torch.diagonal(R))


def rand_perp(Q, n_rest, g):
    X = torch.randn(Q.shape[0], n_rest, generator=g, dtype=torch.float64)
    X -= Q @ (Q.T @ X)
    return torch.linalg.qr(X)[0]


def variants(path, seed=0):
    g = torch.Generator().manual_seed(seed)
    sd = load_file(path)
    out = {"twin": {}, "keep": {}, "strip": {}}
    for k in sd:
        if not k.endswith(".A"):
            continue
        n = k[:-2]
        A, B = sd[k].double(), sd[n + ".B"].double()
        r = A.shape[0]
        qb, rb = torch.linalg.qr(B)
        qa, ra = torch.linalg.qr(A.T)
        u, s, vt = torch.linalg.svd(rb @ ra.T)
        U, V = qb @ u, qa @ vt.T                                   # BA = U diag(s) V^T
        out["twin"][n + ".B"] = haar(B.shape[0], r, g) * s
        out["twin"][n + ".A"] = haar(A.shape[1], r, g).T
        Ur, Vr = rand_perp(U[:, :K], r - K, g), rand_perp(V[:, :K], r - K, g)
        out["keep"][n + ".B"] = torch.cat([U[:, :K], Ur], 1) * s
        out["keep"][n + ".A"] = torch.cat([V[:, :K], Vr], 1).T
        out["strip"][n + ".B"] = U[:, K:] * s[K:]
        out["strip"][n + ".A"] = V[:, K:].T
    return {v: {kk: t.float().contiguous() for kk, t in d.items()} for v, d in out.items()}


def main():
    src, dst, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(dst, exist_ok=True)
    for tag in tags:
        for v, d in variants(os.path.join(src, f"{tag}.safetensors")).items():
            save_file(d, os.path.join(dst, f"{tag}_{v}.safetensors"))
        print("wrote", tag)


if __name__ == "__main__":
    main()
