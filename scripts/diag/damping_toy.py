"""Noise-optimal damping of a dense d-side metric estimated from n gradient rows, against polon's damping level.

Toy world: the merged truth T of a module side is the true metric. An estimator sees n rows g_i ~ N(0, T) and forms
T̂_n = (1/n) Σ g_iᵀ g_i, damped relatively: T̂_n,δ = T̂_n + δ (tr T̂_n / d) I. Its dense step msign(M T̂^-1/2) T̂^-1/2 on the
real window momenta is scored against the reference polon is scored against (T damped as polon's diagonal:
ca T + cb I, D = ca q + cb), by 1 - cos in the Frobenius and T-weighted geometries (lora_playground.metric_oracle).
Reported per side: polon's own relative damping δ_polon = cb / (ca tr T / d), and for each n the error over the δ grid
(δ* = argmin). n is in units of d (n = mult x d rows).

    python scripts/diag/damping_toy.py --moms m.pt --acc a.pt,b.pt --sides 3.k_proj.B,3.up_proj.B --out <json>
"""
import argparse
import json
import os
import sys
import time

import torch

from lora_playground.metric_oracle import cos_err, dense_step, sym_pow

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from head_block_score import truth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", required=True)
    ap.add_argument("--acc", required=True)
    ap.add_argument("--sides", required=True, help="comma list '<layer>.<module>.<side>'")
    ap.add_argument("--mults", default="0.25,1,4,16")
    ap.add_argument("--deltas", default="1e-5,1e-4,1e-3,3e-3,1e-2,3e-2,0.1,0.3,1")
    ap.add_argument("--max_rows", type=int, default=131072)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    dev, dt = torch.device("cuda"), torch.float32
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    moms, fixed, names = mm["moms"], mm["fixed"], mm["names"]
    pay = merge([torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")])
    win = sorted({o for o, _, _ in moms})[1:]
    want = set(a.sides.split(","))
    deltas = [float(x) for x in a.deltas.split(",")]
    gen = torch.Generator(device=dev).manual_seed(0)
    rows = []
    for i, (L, mod) in sorted(names.items()):
        for side in "AB":
            if f"{L}.{mod}.{side}" not in want:
                continue
            f = fixed[(i, side)]
            D, q = f["D"].to(dev), f["q"].to(dev)
            A_ = torch.stack([q, torch.ones_like(q)], 1)
            ca, cb = torch.linalg.lstsq(A_, D.unsqueeze(1)).solution.squeeze(1).tolist()
            d = D.numel()
            T = truth(pay, i, side, dev)[0].double()
            T = 0.5 * (T + T.T)
            lam, V = torch.linalg.eigh(T)
            Th = ((V * lam.clamp_min(0).sqrt()) @ V.T).to(dt)              # sampler: g = z T^1/2
            Tref = (ca * T + cb * torch.eye(d, dtype=torch.float64, device=dev)).to(dt)
            delta_polon = cb / (ca * T.diagonal().mean().item())
            Ms = torch.stack([moms[(o, i, side)] for o in win]).to(dev, dt)
            ref = dense_step(Ms, sym_pow(Tref, -0.5))
            row = dict(layer=L, module=mod, side=side, d=d, delta_polon=delta_polon,
                       truth_rank_frac=(lam > lam.max() * 1e-8).float().mean().item(), grid={})
            for mult in (float(x) for x in a.mults.split(",")):
                n = int(mult * d)
                if n > a.max_rows:
                    continue
                S = torch.zeros(d, d, dtype=dt, device=dev)
                for s0 in range(0, n, 8192):
                    z = torch.randn(min(8192, n - s0), d, dtype=dt, device=dev, generator=gen)
                    g = z @ Th
                    S += g.T @ g
                S = S / n
                w, Vs = torch.linalg.eigh(0.5 * (S + S.T))
                mu = w.mean()
                res = []
                for dl in deltas:
                    Tis = (Vs * (w.clamp_min(0) + dl * mu).rsqrt()) @ Vs.T
                    st = dense_step(Ms, Tis)
                    res.append(dict(delta=dl, fro=cos_err(st, ref).mean().item(),
                                    T=cos_err(st, ref, Tref).mean().item()))
                row["grid"][str(mult)] = res
                bf = min(res, key=lambda x: x["fro"])
                bt = min(res, key=lambda x: x["T"])
                print(json.dumps(dict(side=f"{L}.{mod}.{side}", d=d, n_mult=mult, delta_polon=round(delta_polon, 6),
                                      best_fro=(bf["delta"], round(bf["fro"], 4)), best_T=(bt["delta"], round(bt["T"], 4)),
                                      fro=[round(x["fro"], 3) for x in res], T=[round(x["T"], 3) for x in res])),
                      flush=True)
            rows.append(row)
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            json.dump(dict(moms=a.moms, acc=a.acc, deltas=deltas, rows=rows), open(a.out, "w"), indent=1)
    print(f"DAMPING_TOY_OK rows {len(rows)} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
