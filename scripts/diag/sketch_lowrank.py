"""Can diag + rank-k be estimated with O(d k) state instead of a dense EMA?

The kl-rotdiag-polar-lora rank-k arms truncate a DENSE EMA Q at each refresh
(an oracle for the representation). Here the estimator is streaming:
  * a frequent-directions sketch B (l x d, l = --ell_mult * k) of the EMA
    Q_t = b Q_{t-1} + (1-b) X_tᵀ X_t, X_t = Kᵀ g_A / sqrt(r) (K = chol(C_B^-1);
    B side: X_t = Kᵀ g_Bᵀ / sqrt(r), K = chol(C_A^-1)): each step
    B <- shrink_l([sqrt(b) B; sqrt(1-b) X_t]), shrink = standard FD
    (subtract the (l+1)-th squared singular value);
  * the exact diagonal diag(Q_t), an O(d) EMA of diag(H_t).
The sketch is seeded from the recording's starting metric (its top-l
eigenpairs), standing in for a sketch that had been running all along.
Estimate Q_sk = BᵀB + diag(diag(Q) - diag(BᵀB))_+, then the same KL-selected
diag + rank-k truncation as the arm (structure_kl.lowrank). Scored against the
true EMA at the last recorded step, next to the oracle lowrank(Q_T, k):
closed = 1 - KL/KL_diag (head_tail.kl_best_scale) and lambda_max / lambda_min
of the relative spectrum (structured_rotation.tails).
"""
import argparse
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from structure_kl import damp, logdet, lowrank  # noqa: E402
from structured_rotation import tails  # noqa: E402
from head_tail import kl_best_scale  # noqa: E402

MODS = ["q", "k", "v", "o", "gate", "up", "down"]


def fd_shrink(Y, ell):
    # Y: (m x d), m > ell. Top-ell right singular directions with FD shrinkage.
    G = Y @ Y.T
    ev, U = torch.linalg.eigh(0.5 * (G + G.T))
    ev, U = ev.flip(0).clamp_min(0), U.flip(1)
    cut = ev[ell] if ev.numel() > ell else ev.new_zeros(())
    keep = (ev[:ell] - cut).clamp_min(0)
    V = (U[:, :ell].T @ Y) / ev[:ell].clamp_min(1e-30).sqrt().unsqueeze(1)   # ell x d, orthonormal rows
    return keep.sqrt().unsqueeze(1) * V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream_dir", required=True)
    ap.add_argument("--ks", default="64,256")
    ap.add_argument("--variants", default="raw2,white2,raw4,white4",
                    help="sketch variants: raw|white + ell multiple of k; white = samples scaled by "
                         "the running diagonal D^-1/2 before insertion, reconstructed as "
                         "D^1/2 BᵀB D^1/2")
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    ks = [int(x) for x in a.ks.split(",")]
    files = sorted(glob.glob(os.path.join(a.stream_dir, "step_*.pt")))
    first = torch.load(files[0], map_location="cpu")
    beta = first["curvature_beta"]
    keys = [(i, s) for i in sorted(first["pairs"]) for s in ("A", "B")]
    Q = {k: first["pairs"][k[0]][f"Cd_{k[1]}_before"].to(dev).float() for k in keys}
    diag = {k: Q[k].diagonal().clone() for k in keys}
    variants = [(v.rstrip("0123456789"), int(v.lstrip("rawhite"))) for v in a.variants.split(",")]
    sk = {}
    for k in keys:
        d0 = diag[k].clamp_min(1e-30).rsqrt()
        seeds = {"raw": torch.linalg.eigh(0.5 * (Q[k] + Q[k].T)),
                 "white": torch.linalg.eigh(0.5 * (Q[k] + Q[k].T) * d0.unsqueeze(1) * d0.unsqueeze(0))}
        for kk in ks:
            for kind, mult in variants:
                ev, V = seeds[kind]
                ell = min(mult * kk, Q[k].shape[0] - 1)
                sk[(k, kk, kind, mult)] = ev[-ell:].clamp_min(0).sqrt().unsqueeze(1) * V[:, -ell:].T
    for f in files:
        recs = torch.load(f, map_location="cpu")["pairs"]
        for k in keys:
            rec = recs[k[0]]
            if k[1] == "A":
                g, Ci = rec["gA"].to(dev).float(), rec["CBinv"].to(dev).float()
            else:
                g, Ci = rec["gB"].to(dev).float().T, rec["CAinv"].to(dev).float()
            r = Ci.shape[0]
            Kc = torch.linalg.cholesky(0.5 * (Ci + Ci.T))
            X = Kc.T @ g / r ** 0.5                                   # r x d, XᵀX = gᵀ C⁻¹ g / r
            Q[k].mul_(beta).add_(X.T @ X, alpha=1 - beta)
            diag[k].mul_(beta).add_(X.square().sum(0), alpha=1 - beta)
            Xw = X * diag[k].clamp_min(1e-30).rsqrt().unsqueeze(0)
            for kk in ks:
                for kind, mult in variants:
                    key = (k, kk, kind, mult)
                    ell = sk[key].shape[0]
                    Y = torch.cat([beta ** 0.5 * sk[key], (1 - beta) ** 0.5 * (Xw if kind == "white" else X)])
                    sk[key] = fd_shrink(Y, ell)
    rows = []
    for k in keys:
        T = damp(Q[k], a.delta)
        ldQ = logdet(T)
        kd = kl_best_scale(T, torch.diag(T.diagonal()), ldQ)
        row = {"pair": k[0], "module": MODS[k[0] % 7], "side": k[1], "d": T.shape[0]}
        for kk in ks:
            if kk >= T.shape[0]:
                continue
            fits = {f"oracle{kk}": lowrank(T, kk)}
            sq = diag[k].clamp_min(1e-30).sqrt()
            for kind, mult in variants:
                B = sk[(k, kk, kind, mult)]
                Qs = B.T @ B
                if kind == "white":
                    Qs = sq.unsqueeze(1) * Qs * sq.unsqueeze(0)
                Qs = Qs + torch.diag((diag[k] - Qs.diagonal()).clamp_min(0))
                fits[f"{kind}{mult}_{kk}"] = lowrank(damp(Qs, a.delta), kk)
            for n, S in fits.items():
                row[f"{n}_closed"] = 1 - kl_best_scale(T, S, ldQ) / kd
                row[f"{n}_hi"], row[f"{n}_lo"] = tails(T, 0.5 * (S + S.T))
        rows.append(row)
        print(json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in row.items()}), flush=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
