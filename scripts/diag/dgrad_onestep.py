"""How much of min_D L(D) does ONE gradient step from polon's D capture? Lowering-only (p = 0) closed form:
1 - J_w*(D) = sqrt((k + S1²/S2) / d), S1, S2 = sum / sum of squares of the d - k smallest eigenvalues of C = D^-1/2 T̃ D^-1/2
(best fill z* = S2/S1). Gradient of f = log S2 - 2 log S1 in x = log D: 2 (diag H / tr H - diag H² / tr H²), H = leftover
part of C. Per side: L at polon's D, after one step (best step size on a grid), after n steps, and the iterated-FA D.

    python scripts/diag/dgrad_onestep.py --only 3.up_proj.B,3.q_proj.B --out <json>
"""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from fa_diag_measured import fa_update  # noqa: E402
from head_block_score import truth  # noqa: E402


def L_and_grad(T, x, k):
    ds = torch.exp(0.5 * x)
    lam, V = torch.linalg.eigh(T / ds[:, None] / ds[None, :])
    lb, Vb = lam[:-k], V[:, :-k]
    S1, S2 = lb.sum(), (lb ** 2).sum()
    d = lam.numel()
    L = 1 - math.sqrt((k + (S1 ** 2 / S2).item()) / d)
    dH, dH2 = (Vb ** 2) @ lb, (Vb ** 2) @ lb ** 2
    return L, 2 * (dH / S1 - dH2 / S2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/moms8000_every10_live.pt")
    ap.add_argument("--acc", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p1.pt,"
                                     "/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p2.pt")
    ap.add_argument("--only", required=True)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--nsteps", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, dt = torch.device("cuda"), torch.float64
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    pay = merge([torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")])
    names = {v: k_ for k_, v in mm["names"].items()}
    rows = []
    for s in a.only.split(","):
        L_, mod, side = s.split(".")
        i = names[(int(L_), mod)]
        fx = mm["fixed"][(i, side)]
        D, q = fx["D"].to(dev, dt), fx["q"].to(dev, dt)
        ca, cb = torch.linalg.lstsq(torch.stack([q, torch.ones_like(q)], 1), D.unsqueeze(1)).solution.squeeze(1).tolist()
        d = D.numel()
        T = ca * truth(pay, i, side, dev)[0].to(dt) + cb * torch.eye(d, dtype=dt, device=dev)
        k = min(a.k, d - 16)
        x0 = D.log()
        L0, g = L_and_grad(T, x0, k)
        gn = g / g.abs().max()                         # step sizes in units of max |Δ log D|
        one = {eta: L_and_grad(T, x0 - eta * gn, k)[0] for eta in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)}
        eta_b = min(one, key=one.get)
        # n steps of normalized gradient descent at the best one-step size, halving on increase
        x, Lc, eta, traj = x0.clone(), L0, eta_b, []
        for _ in range(a.nsteps):
            _, gc = L_and_grad(T, x, k)
            xn = x - eta * gc / gc.abs().max()
            Ln, _ = L_and_grad(T, xn, k)
            if Ln < Lc:
                x, Lc = xn, Ln
            else:
                eta /= 2
            traj.append(round(Lc, 5))
        Dfa = D.clone()
        for _ in range(4):
            Dfa = fa_update(T, Dfa, k, 1e-3 * T.diagonal().mean())
        Lfa, _ = L_and_grad(T, Dfa.log(), k)
        corr_fa = torch.corrcoef(torch.stack([-g, Dfa.log() - x0]))[0, 1].item()
        row = dict(side=s, d=d, k=k, L_polon=L0, L_onestep=one[eta_b], eta_onestep=eta_b, onestep_grid=one,
                   L_nsteps=Lc, traj=traj, L_fa=Lfa, corr_negrad_vs_fa_shift=corr_fa)
        rows.append(row)
        print(json.dumps({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in row.items() if k_ != "onestep_grid"}),
              flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(rows, open(a.out, "w"), indent=1)
    print(f"DGRAD_ONESTEP_OK rows {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
