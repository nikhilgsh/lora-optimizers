"""Direct subspace tracking (block PAST) for the diag + rank-k metric, vs the oracle.

Same recording, target and scoring as sketch_lowrank.py. The tracker keeps an
orthonormal W (d x l, l = k + p) and two EMAs under the projection approximation
(Yang 1995, PAST; per step rather than per sample vector, so every operation is a
GEMM):
    Z_t = X_t W_{t-1}                         (r x l)
    C_t = b C_{t-1} + (1-b) X_tᵀ Z_t           (d x l, approximates Q W)
    R_t = b R_{t-1} + (1-b) Z_tᵀ Z_t           (l x l, approximates Wᵀ Q W)
    W_t = orth(C_t R_t⁻¹)
State d l + l², against frequent directions' ell d with ell = 4k. At the end the
rank-l estimate is Q_low = W S Wᵀ with S = sym(W_tᵀ C_t) projected (Rayleigh-Ritz
on the tracked subspace), truncated to its top-l eigenpairs (PSD), then
Q_sk = Q_low + Diag(diag(Q) - diag(Q_low))_+ (exact diagonal EMA) and the arm's
KL-selected diag + rank-k truncation (structure_kl.lowrank).
Seeded from the recording's starting metric Q0: W0 = top-l eigenvectors,
C0 = Q0 W0, R0 = W0ᵀ Q0 W0 (a tracker that had been running all along).
Variants: p = 0 (the tracker is exactly rank k) and p = --p (oversampled).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream_dir", required=True)
    ap.add_argument("--ks", default="64,256")
    ap.add_argument("--p", type=int, default=64)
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
    tr = {}
    for k in keys:
        d = Q[k].shape[0]
        V = torch.linalg.eigh(0.5 * (Q[k] + Q[k].T))[1]
        for kk in ks:
            for p in (0, a.p):
                l = min(kk + p, d)
                W = V[:, -l:].clone()
                C = Q[k] @ W
                tr[(k, kk, p)] = [W, C, W.T @ C]
    for f in files:
        recs = torch.load(f, map_location="cpu")["pairs"]
        for k in keys:
            rec = recs[k[0]]
            if k[1] == "A":
                g, Ci = rec["gA"].to(dev).float(), rec["CBinv"].to(dev).float()
            else:
                g, Ci = rec["gB"].to(dev).float().T, rec["CAinv"].to(dev).float()
            r = Ci.shape[0]
            X = torch.linalg.cholesky(0.5 * (Ci + Ci.T)).T @ g / r ** 0.5
            Q[k].mul_(beta).add_(X.T @ X, alpha=1 - beta)
            diag[k].mul_(beta).add_(X.square().sum(0), alpha=1 - beta)
            for kk in ks:
                for p in (0, a.p):
                    W, C, R = tr[(k, kk, p)]
                    Z = X @ W
                    C.mul_(beta).add_(X.T @ Z, alpha=1 - beta)
                    R.mul_(beta).add_(Z.T @ Z, alpha=1 - beta)
                    Rs = 0.5 * (R + R.T)
                    Wn = torch.linalg.solve(Rs + 1e-12 * Rs.diagonal().mean() * torch.eye(Rs.shape[0]), C.T).T
                    tr[(k, kk, p)][0] = torch.linalg.qr(Wn)[0]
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
            for p in (0, a.p):
                W, C, _ = tr[(k, kk, p)]
                S = W.T @ C
                lam, Vs = torch.linalg.eigh(0.5 * (S + S.T))
                Ql = ((W @ Vs) * lam.clamp_min(0)) @ (W @ Vs).T
                Qs = Ql + torch.diag((diag[k] - Ql.diagonal()).clamp_min(0))
                fits[f"track_p{p}_{kk}"] = lowrank(damp(Qs, a.delta), kk)
            for n, S in fits.items():
                row[f"{n}_closed"] = 1 - kl_best_scale(T, S, ldQ) / kd
                row[f"{n}_hi"], row[f"{n}_lo"] = tails(T, 0.5 * (S + S.T))
        rows.append(row)
        print(json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in row.items()}), flush=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
