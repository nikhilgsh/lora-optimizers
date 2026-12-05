"""Does a diagonal + rank-k structure regularize a noisy metric estimate? (no EMA: n iid Gaussian rows)

Toy world as damping_toy.py: the merged truth T of a side is the true metric; T̂_n = (1/n) Σ g_iᵀ g_i, g_i ~ N(0, T).
Metrics built from T̂_n at relative damping δ (μ = δ tr T̂_n / d), scored on the real window momenta against the reference
polon is scored against (ca T + cb I), 1 - cos in the Frobenius and T-weighted geometries:
  dense   T̂_n + μ I
  trunc   D = diag(T̂_n) + μ; exact eigenpairs of D^-1/2 T̂_n D^-1/2, k kept by the KL score, filler 1
  nys     same D; eigenpairs of the Nyström approximation from an ℓ-column Gaussian probe, k of the ℓ kept by KL score
  diag    D alone
    python scripts/diag/sketch_toy.py --moms m.pt --acc a.pt,b.pt --sides ... --out <json>
"""
import argparse
import json
import os
import sys
import time

import torch

from lora_playground.metric_oracle import cos_err, dense_step, lowrank_step, sym_pow

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from head_block_score import truth  # noqa: E402


def kl_pick(lam, V, k):
    lam = lam.clamp_min(lam.max() * 1e-12)
    idx = (lam - 1 - lam.log()).topk(min(k, lam.numel())).indices
    return V[:, idx], lam[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", required=True)
    ap.add_argument("--acc", required=True)
    ap.add_argument("--sides", required=True)
    ap.add_argument("--mults", default="0.25,1,4,16")
    ap.add_argument("--deltas", default="1e-4,1e-3,3e-3,1e-2,3e-2,0.1,0.3,1")
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--no_cap", action="store_true", help="do not cap k at d // 2 (polon's cap) — for testing ranks above it")
    ap.add_argument("--ell", type=int, default=272)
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
            D0, q = f["D"].to(dev), f["q"].to(dev)
            A_ = torch.stack([q, torch.ones_like(q)], 1)
            ca, cb = torch.linalg.lstsq(A_, D0.unsqueeze(1)).solution.squeeze(1).tolist()
            d = D0.numel()
            k = a.k if a.no_cap else min(a.k, d // 2)
            assert k + (a.ell - a.k) <= d, (k, a.ell, d)
            ell = min(k + (a.ell - a.k), d)
            T = truth(pay, i, side, dev)[0].double()
            T = 0.5 * (T + T.T)
            lam, V = torch.linalg.eigh(T)
            Th = ((V * lam.clamp_min(0).sqrt()) @ V.T).to(dt)
            Tref = (ca * T + cb * torch.eye(d, dtype=torch.float64, device=dev)).to(dt)
            delta_polon = cb / (ca * T.diagonal().mean().item())
            Ms = torch.stack([moms[(o, i, side)] for o in win]).to(dev, dt)
            ref = dense_step(Ms, sym_pow(Tref, -0.5))
            sc = lambda st: (cos_err(st, ref).mean().item(), cos_err(st, ref, Tref).mean().item())
            row = dict(layer=L, module=mod, side=side, d=d, k=k, ell=ell, delta_polon=delta_polon, grid={})
            for mult in (float(x) for x in a.mults.split(",")):
                n = int(mult * d)
                if n > a.max_rows:
                    continue
                S = torch.zeros(d, d, dtype=dt, device=dev)
                for s0 in range(0, n, 8192):
                    g = torch.randn(min(8192, n - s0), d, dtype=dt, device=dev, generator=gen) @ Th
                    S += g.T @ g
                S = 0.5 * (S + S.T) / n
                w, Vs = torch.linalg.eigh(S)
                mu0 = S.diagonal().mean()
                Om = torch.randn(d, ell, dtype=dt, device=dev, generator=gen)
                res = []
                for dl in deltas:
                    mu = dl * mu0
                    st_dense = dense_step(Ms, (Vs * (w.clamp_min(0) + mu).rsqrt()) @ Vs.T)
                    D = S.diagonal() + mu
                    ds = D.sqrt()
                    R = S / ds[:, None] / ds[None, :] + torch.diag(mu / D)
                    lr, Vr = torch.linalg.eigh(R)
                    Ut, Kt = kl_pick(lr, Vr, k)
                    Y = R @ Om                                        # Nyström of R from the probe
                    C = Om.T @ Y
                    Lc = torch.linalg.cholesky(0.5 * (C + C.T) + 1e-6 * C.diagonal().mean() * torch.eye(ell, device=dev))
                    F = torch.linalg.solve_triangular(Lc, Y.T, upper=False).T     # R_nys = F Fᵀ
                    Uf, sf, _ = torch.linalg.svd(F, full_matrices=False)
                    Un, Kn = kl_pick(sf ** 2, Uf, k)
                    one = torch.ones(k, dtype=dt, device=dev)
                    e = dict(delta=dl, dense=sc(st_dense), trunc=sc(lowrank_step(Ms, ds, Ut, Kt)),
                             nys=sc(lowrank_step(Ms, ds, Un, Kn)), diag=sc(lowrank_step(Ms, ds, Ut, one)))
                    res.append(e)
                row["grid"][str(mult)] = res
                print(json.dumps(dict(side=f"{L}.{mod}.{side}", d=d, n_mult=mult, delta_polon=round(delta_polon, 5),
                                      T={m: [round(x[m][1], 3) for x in res] for m in ("dense", "trunc", "nys", "diag")})),
                      flush=True)
            rows.append(row)
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            json.dump(dict(deltas=deltas, rows=rows), open(a.out, "w"), indent=1)
    print(f"SKETCH_TOY_OK rows {len(rows)} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
