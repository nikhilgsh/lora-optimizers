"""Is the optimal diagonal of the exact finite-r objective different from the small-r surrogate's?

Objective: J_r(D) = min over the top-k values of polar_deteq_T_torch(a, r), a = {a_top (k free values), λ_{k+1..d}(C)},
C = D^-1/2 T̃ D^-1/2 (lowering-only family: exact top-k eigenvectors, any gains). Surrogate: L(D) = J_w with one common
top level (closed form). Per side: J_r and L at polon's D, at the surrogate fixed point D_fp (dgrad_fixedpoint.py's
D_j <- D_j rho_j), and at the finite-r descent optimum D_r started from each of them (normalized gradient steps in
log D with backtracking; ∂J_r/∂x_j = -Σ_{i>k} (∂J_r/∂a_i) λ_i u_ij² by autograd on the spectrum).

    python scripts/diag/dgrad_finite_r.py --only 3.k_proj.B,3.q_proj.B --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import torch

from lora_playground.polar_deteq import polar_deteq_T_torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from head_block_score import truth  # noqa: E402


def spec(T, x):
    ds = torch.exp(0.5 * x)
    return torch.linalg.eigh(T / ds[:, None] / ds[None, :])


def L_sur(lam, k):
    lb = lam[:-k]
    return 1 - math.sqrt((k + (lb.sum() ** 2 / (lb ** 2).sum()).item()) / lam.numel())


def best_top(lb, k, r, inner=60):
    """min over the k top values of J_r: common level z* = S2/S1 start, then Adam on log a_top."""
    z0 = ((lb ** 2).sum() / lb.sum()).item()
    la = torch.full((k,), math.log(z0), dtype=lb.dtype, device=lb.device, requires_grad=True)
    opt = torch.optim.Adam([la], lr=0.05)
    best = (float("inf"), None)
    for _ in range(inner):
        J = polar_deteq_T_torch(torch.cat([la.exp(), lb]), r)
        if J.item() < best[0]:
            best = (J.item(), la.detach().clone())
        opt.zero_grad()
        J.backward()
        opt.step()
    return best


def J_and_grad(T, x, k, r, la):
    lam, V = spec(T, x)
    lb = lam[:-k].clone().requires_grad_(True)
    J = polar_deteq_T_torch(torch.cat([la.exp(), lb]), r)
    (phi,) = torch.autograd.grad(J, lb)
    Vb = V[:, :-k]
    return J.item(), -(Vb ** 2) @ (phi * lam[:-k]), lam


def descend(T, x0, k, r, iters, log):
    x = x0.clone()
    lam, _ = spec(T, x)
    Jc, la = best_top(lam[:-k], k, r)
    eta, traj = 0.5, [Jc]
    for it in range(iters):
        _, g, _ = J_and_grad(T, x, k, r, la)
        g = g - g.mean()
        step = g / g.abs().max()
        while eta > 1e-3:
            xn = x - eta * step
            lamn, _ = spec(T, xn)
            Jn, lan = best_top(lamn[:-k], k, r, inner=30)
            if Jn < Jc:
                x, Jc, la = xn, Jn, lan
                eta *= 1.5
                break
            eta /= 2
        traj.append(Jc)
        if log:
            print(f"    it {it} J_r {Jc:.5f} eta {eta:.3g}", flush=True)
        if eta <= 1e-3:
            break
    return x, traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/moms8000_every10_live.pt")
    ap.add_argument("--acc", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p1.pt,"
                                     "/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p2.pt")
    ap.add_argument("--only", required=True)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--r", type=int, default=256)
    ap.add_argument("--fp_iters", type=int, default=8)
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, dt = torch.device("cuda"), torch.float64
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    pay = merge([torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")])
    names = {v: k_ for k_, v in mm["names"].items()}
    rows = []
    for s in a.only.split(","):
        t0 = time.time()
        L_, mod, side = s.split(".")
        i = names[(int(L_), mod)]
        fx = mm["fixed"][(i, side)]
        D, q = fx["D"].to(dev, dt), fx["q"].to(dev, dt)
        ca, cb = torch.linalg.lstsq(torch.stack([q, torch.ones_like(q)], 1), D.unsqueeze(1)).solution.squeeze(1).tolist()
        d = D.numel()
        T = ca * truth(pay, i, side, dev)[0].to(dt) + cb * torch.eye(d, dtype=dt, device=dev)
        k = min(a.k, d - 16)
        x_pol = D.log()
        x_fp = x_pol.clone()                                   # surrogate fixed point
        for _ in range(a.fp_iters):
            lam, V = spec(T, x_fp)
            Vb, lb = V[:, :-k], lam[:-k]
            dH, dH2 = (Vb ** 2) @ lb, (Vb ** 2) @ lb ** 2
            x_fp = x_fp + ((dH2 / dH2.sum()) / (dH / dH.sum())).clamp_min(1e-6).log()
            x_fp = x_fp - x_fp.mean() + x_pol.mean()
        row = dict(side=s, d=d, k=k, r=a.r)
        for n, x0 in (("polon", x_pol), ("fp", x_fp)):
            lam, _ = spec(T, x0)
            row[f"L_{n}"] = L_sur(lam, k)
            print(f"  {s} start {n}: L {row[f'L_{n}']:.4f}", flush=True)
            xr, traj = descend(T, x0, k, a.r, a.iters, True)
            row[f"Jr_{n}"], row[f"Jr_opt_from_{n}"] = traj[0], traj[-1]
            lam_r, _ = spec(T, xr)
            row[f"L_at_Dr_from_{n}"] = L_sur(lam_r, k)
            dx = (xr - x_fp)
            row[f"logD_r_minus_fp_std_from_{n}"] = (dx - dx.mean()).std().item()
            row[f"traj_{n}"] = traj
        row["sec"] = time.time() - t0
        rows.append(row)
        print(json.dumps({k_: (round(v, 5) if isinstance(v, float) else v) for k_, v in row.items()
                          if not k_.startswith("traj")}), flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(rows, open(a.out, "w"), indent=1)
    print(f"DGRAD_FINITE_R_OK rows {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
