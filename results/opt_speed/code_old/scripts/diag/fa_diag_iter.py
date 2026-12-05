"""Does an iterated factor-analysis (EM-style) diagonal close the diagonal gap? Exact fixed-D bound along the iteration.

Iteration (T̃ the polon-damped truth; start D_0 = polon's D):
    b, V = eig(D^-1/2 T̃ D^-1/2) (largest k kept, b_i > 1 only),
    Λ Λᵀ = D^1/2 V_k diag(b_k - 1) V_kᵀ D^1/2,   D <- max(diag(T̃ - Λ Λᵀ), floor).
The fixed point is the factor-analysis stationarity condition Ψ = diag(T̃ - ΛΛᵀ) (one step = the 'fa' start of
spectral_bound_D.py). Per iteration: L(D) = the exact small-r bound (spectral_bound_D.exact_L) and, at the first, last and
best iterate, the finite-r deterministic equivalent. Compared with L(D_polon) and the descent optimum L(D*) where present.

    python scripts/diag/fa_diag_iter.py --only <sides> --iters 8 --out <json>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from lora_playground.polar_deteq import polar_deteq_T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from head_block_score import truth  # noqa: E402
from spectral_bound_D import boxes, exact_L, spec  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/moms8000_every10_live.pt")
    ap.add_argument("--acc", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p1.pt,"
                                     "/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p2.pt")
    ap.add_argument("--only", required=True)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--r", type=int, default=256)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--floor", type=float, default=1e-3, help="D floor as a fraction of mean diag T̃")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, dt = torch.device("cuda"), torch.float64
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    pay = merge([torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")])
    names = {v: k_ for k_, v in mm["names"].items()}
    rows = []
    for s in a.only.split(","):
        t0 = time.time()
        L, mod, side = s.split(".")
        i = names[(int(L), mod)]
        fx = mm["fixed"][(i, side)]
        D, q = fx["D"].to(dev, dt), fx["q"].to(dev, dt)
        ca, cb = torch.linalg.lstsq(torch.stack([q, torch.ones_like(q)], 1), D.unsqueeze(1)).solution.squeeze(1).tolist()
        d = D.numel()
        Tt = ca * truth(pay, i, side, dev)[0].to(dt) + cb * torch.eye(d, dtype=dt, device=dev)
        k = min(a.k, d - 16)
        ps = sorted(set(list(range(0, k + 1, max(1, k // 32))) + [k]))
        fl = a.floor * Tt.diagonal().mean()
        Dc, traj = D.clone(), []
        for it in range(a.iters + 1):
            b = spec(Tt, Dc.log()).cpu().numpy()
            v, p_, z = exact_L(b, k, ps)
            traj.append(dict(it=it, L=float(v), p=p_, z=float(z), floor_frac=float((Dc <= fl * 1.0001).double().mean())))
            print(f"  {s} it {it} L {v:.4f} p {p_}", flush=True)
            if it == a.iters:
                break
            ds = Dc.sqrt()
            lam, V = torch.linalg.eigh(Tt / ds[:, None] / ds[None, :])
            lam, V = lam[-k:], V[:, -k:]
            keep = lam > 1
            Vk = V[:, keep] * ds[:, None]
            LL_diag = ((Vk ** 2) * (lam[keep] - 1)).sum(1)
            Dc = (Tt.diagonal() - LL_diag).clamp_min(fl)
        ib = min(range(len(traj)), key=lambda j: traj[j]["L"])

        def deteq(Dv):
            b = spec(Tt, Dv.log()).cpu().numpy()
            v, p_, z = exact_L(b, k, ps)
            return float(polar_deteq_T(np.maximum(np.clip(z, *boxes(b, k, p_)), 1e-12), a.r).J)
        row = dict(layer=int(L), module=mod, side=side, d=d, k=k, traj=traj, best_it=ib,
                   L_polon=traj[0]["L"], L_fa1=traj[1]["L"] if len(traj) > 1 else None, L_last=traj[-1]["L"],
                   L_best=traj[ib]["L"], deteq_polon=deteq(D), deteq_last=deteq(Dc), sec=time.time() - t0)
        rows.append(row)
        print(json.dumps({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in row.items() if k_ != "traj"}),
              flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(rows, open(a.out, "w"), indent=1)
    print(f"FA_DIAG_ITER_OK rows {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
