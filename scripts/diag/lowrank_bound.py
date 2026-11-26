"""Lower bound on the update error of ANY diagonal + rank-r d-side metric shared across L consecutive momenta.

For P = diag-part + rank r, P^-1 = D^-1 + E with rank(E) <= r, so every row of the polar update
Δ_t(P) = (M_t P^-1 M_tᵀ)^-1/2 M_t P^-1 lies in rowspace(M_t D^-1) + rowspace(E). Over a window t0..t0+L-1, with
A_h = the unit-norm dense update (true metric Q), V = stack of the A_h, and Π = the projector off the combined row
space S of the M_h D^-1, any P with E fixed over the window satisfies
    mean_h (1 - cos(Δ_h(P), A_h)) >= (1 / 2L) Σ_{i > r} σ_i(V Π)^2
(‖A - B‖² = 2(1 - cos) for unit A, B; B_h lies in S + rowspace(E); Eckart-Young on the r-dim rowspace(E)).
Q = the truth damped as the step's diagonal (D = ca q + cb => Q = ca T + cb I, as fullmetric_step --matched).
Also reported over the same windows: polon's current metric and the diagonal alone (mean 1 - cos).
The bound is vacuous (0) once dim S = L r reaches d.

    python scripts/diag/lowrank_bound.py --moms moms.pt --acc a.pt[,b.pt] --Ls 1,2,5,10,20 --out <json>
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from fullmetric_step import cosd, step  # noqa: E402
from head_block_score import truth  # noqa: E402


def dense_update(M, Q):
    X = torch.linalg.solve(Q, M.T).T                 # M Q^-1
    w, V = torch.linalg.eigh(0.5 * ((X @ M.T) + (X @ M.T).T))
    Y = (V * w.clamp_min(1e-300).rsqrt()) @ V.T @ X
    return Y / Y.norm()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", required=True)
    ap.add_argument("--acc", required=True)
    ap.add_argument("--Ls", default="1,2,5,10,20")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    moms, fixed, names = mm["moms"], mm["fixed"], mm["names"]
    pays = [torch.load(p, map_location="cpu", weights_only=False) for p in a.acc.split(",")]
    pay = merge(pays) if len(pays) > 1 else pays[0]
    offs = sorted({o for o, _, _ in moms})
    Ls = [int(x) for x in a.Ls.split(",")]
    rows = []
    for i, (L_, mod) in sorted(names.items()):
        for side in "AB":
            f = fixed[(i, side)]
            D, q, U, K = (f[x].to(dev) for x in ("D", "q", "U", "K"))
            r = moms[(0, i, side)].shape[0]
            T, _ = truth(pay, i, side, dev)
            A_ = torch.stack([q, torch.ones_like(q)], 1)
            ca, cb = torch.linalg.lstsq(A_, D.unsqueeze(1)).solution.squeeze(1).tolist()
            dd = D.numel()
            Q = ca * T.double() + cb * torch.eye(dd, dtype=torch.float64, device=dev)
            ds = D.sqrt()
            Wcur = (1.0 / ds)[:, None] * (U * (K.rsqrt() - 1)) @ U.T + torch.diag(1.0 / ds)
            Ms = [moms[(o, i, side)].double().to(dev) for o in offs]
            A = [dense_update(M, Q) for M in Ms]
            cur = [cosd(step(M, Wcur), Ah) for M, Ah in zip(Ms, A)]
            dia = [cosd(step(M, torch.diag(1.0 / ds)), Ah) for M, Ah in zip(Ms, A)]
            for L in Ls:
                if L > len(Ms):
                    continue
                S = torch.cat([M / D[None, :] for M in Ms[:L]], 0)          # rows spanning the diagonal updates
                if S.shape[0] >= dd:
                    bound = 0.0
                else:
                    Qs = torch.linalg.qr(S.T).Q                            # d x Lr orthonormal basis of S
                    V = torch.cat(A[:L], 0)
                    VP = V - (V @ Qs) @ Qs.T
                    sv = torch.linalg.svdvals(VP)
                    bound = (sv[r:] ** 2).sum().item() / (2 * L)
                rows.append(dict(layer=L_, module=mod, side=side, d=dd, L=L, bound=bound,
                                 current=sum(cur[:L]) / L, diag=sum(dia[:L]) / L))
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}),
                      flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(moms=a.moms, acc=a.acc, rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
