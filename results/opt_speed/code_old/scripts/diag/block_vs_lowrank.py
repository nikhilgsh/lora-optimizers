"""Shampoo-style blocking vs diagonal + low-rank for polon's d-side metric, per module side, at matched storage.

TRUTH: scripts/diag/dside_kl_fit.py's T_A / T_B (the one-sided estimator's d-side target, B128 step gradient at a frozen
checkpoint), from its saved accumulators (two disjoint data passes merged), damped T̃ = T/λ_max + δI.

METRICS (oracles built from T̃ itself, each scored by KL(T̃‖M) at M's best overall scale, head_tail.kl_best_scale):
  diag      diag(T̃)
  blk{b}    blockdiag of the contiguous b x b diagonal blocks of T̃ (Distributed Shampoo's blocking of one factor,
            coordinates in their natural order): b numbers per d-column
  orc{k}    diag(T̃) + the k KL-selected eigen-corrections of D^-1/2 T̃ D^-1/2 (structure_kl.lowrank's formula, one eigh
            shared over k): k (U) numbers per d-column for the oracle, ~2k + p (U + Ny) for the Nyström estimator
  nys       the metric the checkpoint's optimizer applies (dside_kl_fit's `used` state: D, U, K)
closed(M) = 1 - KL(T̃‖M)/KL(T̃‖diag).

  python scripts/diag/block_vs_lowrank.py --acc /mnt/ceph/.../_step1125.pt,/mnt/ceph/.../b2__step1125.pt \
      --out results/block_vs_lowrank/step1125.json
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge, ustat_T  # noqa: E402
from head_tail import kl_best_scale  # noqa: E402
from metric_vs_truth import used_dense  # noqa: E402
from structure_kl import damp, logdet  # noqa: E402


def blockdiag(T, b):
    out = torch.zeros_like(T)
    for s in range(0, T.shape[0], b):
        out[s:s + b, s:s + b] = T[s:s + b, s:s + b]
    return out


def lowrank_multi(Q, ks):
    """structure_kl.lowrank(Q, k) for every k in ks from one eigendecomposition."""
    dvec = Q.diagonal()
    s = dvec.rsqrt()
    lam, V = torch.linalg.eigh(s.unsqueeze(1) * Q * s.unsqueeze(0))
    lam = lam.clamp_min(1e-12)
    g = lam.log().mean().exp()
    ln = lam / g
    order = torch.argsort(ln - 1 - ln.log(), descending=True)
    h = dvec.sqrt()
    eye = torch.eye(Q.shape[0], device=Q.device, dtype=Q.dtype)
    out = {}
    for k in ks:
        idx = order[:k]
        Vk = V[:, idx]
        M = eye + (Vk * (ln[idx] - 1)) @ Vk.T
        out[k] = g * h.unsqueeze(1) * M * h.unsqueeze(0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", required=True, help="comma list of dside_kl_fit accumulators of one checkpoint")
    ap.add_argument("--blocks", default="64,128,256,512")
    ap.add_argument("--ks", default="64,128,256,512")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    pays = [torch.load(p, weights_only=False, mmap=True) for p in a.acc.split(",")]
    pay = merge(pays) if len(pays) > 1 else pays[0]
    meta = pay["meta"]
    delta, M, accum, r = meta["delta"], meta["M"], meta["accum"], meta["lora_r"]
    dev = torch.device("cuda")
    bs = [int(x) for x in a.blocks.split(",")]
    ks = [int(x) for x in a.ks.split(",")]
    rows = []
    for i, (L, mod) in sorted(pay["meta"]["names"].items(), key=lambda x: int(x[0])):
        i = int(i)
        for s in "AB":
            g = lambda k: pay["acc"][f"{i}|{k}"].to(dev).double()
            H = g(f"H{s}0") + g(f"H{s}1")
            S = g(f"S{s}0") + g(f"S{s}1")
            if s == "B":
                S = S.T
            T = ustat_T(H, S, M, accum, r)
            del H, S
            Tt = damp(T, delta)
            ldT = logdet(Tt)
            d = Tt.shape[0]
            kd = kl_best_scale(Tt, torch.diag(Tt.diagonal()), ldT)
            row = dict(pair=i, layer=L, module=mod, side=s, d=d, kl_diag=kd)
            for b in bs:
                if b < d:
                    row[f"closed_blk{b}"] = 1 - kl_best_scale(Tt, blockdiag(Tt, b), ldT) / kd
            for k, Mk in lowrank_multi(Tt, [k for k in ks if k < d]).items():
                row[f"closed_orc{k}"] = 1 - kl_best_scale(Tt, Mk, ldT) / kd
            D, U, K = (None if x is None else x.to(dev).double() for x in pay["used"][f"{i}|{s}"])
            if U is not None:
                row["closed_nys"] = 1 - kl_best_scale(Tt, used_dense(D, U, K), ldT) / kd
            rows.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            del T, Tt
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), step=meta["step"], M=M, rows=rows, seconds=time.time() - t0), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
