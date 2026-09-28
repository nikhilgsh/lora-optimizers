"""Nyström estimators for the diag + rank-k metric, against the dense-EMA oracle.

Same recording, target and scoring as sketch_lowrank.py (frequent directions).
A Nyström sketch keeps the exact linear action Y = Q Ω of the EMA on a thin probe
Ω (d x l, l = k + p); each step Y <- b Y + (1-b) X_tᵀ (X_t Ω), two thin GEMMs.
The fixed-rank PSD reconstruction (Tropp, Yurtsever, Udell & Cevher 2017):
    nu = eps * ||Y||,  Y_nu = Y + nu Ω,  C = chol(Ωᵀ Y_nu),  F = Y_nu C^-T,
    F = U S Vᵀ (thin),  Q_low = U (S² - nu I)_+ Uᵀ, rank-l.
Estimate Q_sk = Q_low + Diag(diag(Q) - diag(Q_low))_+ with the exact diagonal
EMA, then the arm's KL-selected diag + rank-k truncation (structure_kl.lowrank).

Variants (x raw | white; white = probes and samples in D0^-1/2 coordinates, D0 =
the recording's starting diagonal, mapped back at the end):
  full_warm   Y accumulated over the whole recording, seeded Y0 = Q0 Ω (what a
              sketch that had been running would hold); Ω = [top-k eigenvectors
              of Q0 | p Gaussian columns], orthonormalised
  full_cold   the same with Ω = l Gaussian columns
  win_warm    Y from the LAST --window samples only (EMA weights, Y0 = 0), Ω warm
  reseed      what a training run can do: every --window steps reconstruct Q̂ (rank-l
              Nyström + exact diagonal), set Ω = [top-k eigenvectors of Q̂ | p fresh
              Gaussian columns] and re-seed Y = Q̂ Ω, then keep accumulating
Target: the true EMA at the last recorded step.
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


def nystrom(Y, Om, eps=2.2e-16 * 1e4):
    nu = eps * Y.norm()
    Yn = Y + nu * Om
    Bm = Om.T @ Yn
    C = torch.linalg.cholesky(0.5 * (Bm + Bm.T))
    F = torch.linalg.solve_triangular(C, Yn.T, upper=False).T      # Yn C^-T
    U, S, _ = torch.linalg.svd(F, full_matrices=False)
    lam = (S.square() - nu).clamp_min(0)
    return (U * lam) @ U.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream_dir", required=True)
    ap.add_argument("--ks", default="64,256")
    ap.add_argument("--p", type=int, default=64)
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    ks = [int(x) for x in a.ks.split(",")]
    files = sorted(glob.glob(os.path.join(a.stream_dir, "step_*.pt")))
    first = torch.load(files[0], map_location="cpu")
    beta = first["curvature_beta"]
    keys = [(i, s) for i in sorted(first["pairs"]) for s in ("A", "B")]
    Q = {k: first["pairs"][k[0]][f"Cd_{k[1]}_before"].to(dev).double() for k in keys}
    diag = {k: Q[k].diagonal().clone() for k in keys}
    st = {}
    for k in keys:
        d = Q[k].shape[0]
        s0 = diag[k].clamp_min(1e-30).rsqrt()
        for kind in ("raw", "white"):
            Q0 = Q[k] if kind == "raw" else s0.unsqueeze(1) * Q[k] * s0.unsqueeze(0)
            V = torch.linalg.eigh(0.5 * (Q0 + Q0.T))[1]
            for kk in ks:
                ell = min(kk + a.p, d)
                warm = torch.linalg.qr(torch.cat([V[:, -kk:], torch.randn(d, ell - kk, dtype=Q0.dtype)], 1))[0]
                cold = torch.linalg.qr(torch.randn(d, ell, dtype=Q0.dtype))[0]
                st[(k, kind, kk, "full_warm")] = [warm, Q0 @ warm]
                st[(k, kind, kk, "full_cold")] = [cold, Q0 @ cold]
                st[(k, kind, kk, "win_warm")] = [warm, torch.zeros_like(warm)]
                st[(k, kind, kk, "reseed")] = [warm.clone(), Q0 @ warm]
        st[(k, "s0")] = s0
    for t, f in enumerate(files):
        recs = torch.load(f, map_location="cpu")["pairs"]
        in_window = t >= len(files) - a.window
        for k in keys:
            rec = recs[k[0]]
            if k[1] == "A":
                g, Ci = rec["gA"].to(dev).double(), rec["CBinv"].to(dev).double()
            else:
                g, Ci = rec["gB"].to(dev).double().T, rec["CAinv"].to(dev).double()
            r = Ci.shape[0]
            X = torch.linalg.cholesky(0.5 * (Ci + Ci.T)).T @ g / r ** 0.5
            Q[k].mul_(beta).add_(X.T @ X, alpha=1 - beta)
            diag[k].mul_(beta).add_(X.square().sum(0), alpha=1 - beta)
            Xs = {"raw": X, "white": X * st[(k, "s0")].unsqueeze(0)}
            for kind in ("raw", "white"):
                for kk in ks:
                    for var in ("full_warm", "full_cold", "win_warm", "reseed"):
                        if var == "win_warm" and not in_window:
                            continue
                        Om, Y = st[(k, kind, kk, var)]
                        Y.mul_(beta).add_(Xs[kind].T @ (Xs[kind] @ Om), alpha=1 - beta)
                        if var == "reseed" and (t + 1) % a.window == 0 and t + 1 < len(files):
                            dk = diag[k] if kind == "raw" else diag[k] * st[(k, "s0")].square()
                            Ql = nystrom(Y, Om)
                            Qh = Ql + torch.diag((dk - Ql.diagonal()).clamp_min(0))
                            V = torch.linalg.eigh(0.5 * (Qh + Qh.T))[1]
                            ell = Om.shape[1]
                            On = torch.linalg.qr(torch.cat([V[:, -kk:], torch.randn(Qh.shape[0], ell - kk,
                                                            dtype=Qh.dtype)], 1))[0]
                            st[(k, kind, kk, var)] = [On, Qh @ On]
    rows = []
    for k in keys:
        T = damp(Q[k].float(), a.delta)            # score in float32 (as sketch_lowrank does)
        ldQ = logdet(T)
        kd = kl_best_scale(T, torch.diag(T.diagonal()), ldQ)
        row = {"pair": k[0], "module": MODS[k[0] % 7], "side": k[1], "d": T.shape[0]}
        sq = st[(k, "s0")].reciprocal().float()
        for kk in ks:
            if kk >= T.shape[0]:
                continue
            fits = {f"oracle{kk}": lowrank(T, kk)}
            for kind in ("raw", "white"):
                for var in ("full_warm", "full_cold", "win_warm", "reseed"):
                    Om, Y = st[(k, kind, kk, var)]
                    Ql = nystrom(Y, Om).float()
                    if kind == "white":
                        Ql = sq.unsqueeze(1) * Ql * sq.unsqueeze(0)
                    Qs = Ql + torch.diag((diag[k].float() - Ql.diagonal()).clamp_min(0))
                    fits[f"{kind}_{var}_{kk}"] = lowrank(damp(Qs.float(), a.delta), kk)
            for n, S in fits.items():
                row[f"{n}_closed"] = 1 - kl_best_scale(T, S, ldQ) / kd
                row[f"{n}_hi"], row[f"{n}_lo"] = tails(T, 0.5 * (S + S.T))
        rows.append(row)
        print(json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in row.items()}), flush=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
