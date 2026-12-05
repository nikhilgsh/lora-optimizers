"""KL-objective subspace tracker for the diag + rank-k metric, vs the oracle.

Family, in diagonally whitened coordinates R = D^-1/2 Q D^-1/2 (D = exact diagonal EMA):
    R̂ = I + U (K - I) Uᵀ,  Uᵀ U = I,  so  R̂⁻¹ = I + U (K⁻¹ - I) Uᵀ,  log det R̂ = log det K.
KL(R‖R̂) = 1/2 [tr R + tr(T (K⁻¹ - I)) + log det K - d],  T = Uᵀ R U, minimised by K = T;
the improvement over the diagonal is then J(U) = tr T - log det T - k (each eigen-direction
of T contributes lam - log lam - 1). Its maximiser is the oracle arm's KL-selected
truncation (structure_kl.lowrank without the free scale), so this tracks the same object.
Grassmann gradient: G = (I - U Uᵀ) Y (I - T⁻¹), Y = R U, T = Uᵀ Y.
Streaming: Y_t = b Y_{t-1} + (1-b) R_t U, R_t U = X̃_tᵀ (X̃_t U), X̃_t = X_t D^-1/2.
Modes:
  step{eta}    U <- orth(U + eta G) after every step (Y carried, projection approximation)
  win{W}_{eta} U fixed for W steps while Y keeps accumulating; then one update
               U <- orth(U + eta G) (Y carried into the new basis, as in step mode)
  frozen       U never moves (only K = T is tracked): the stale-subspace baseline
Seed: U0 = the KL-selected top-k eigenvectors of R at the recording's first step.
Estimate: Q̂ = D^1/2 (I + U (T - I) Uᵀ) D^1/2 with T = Uᵀ R_hat U from the tracked Y, scored
against the true EMA at the last step (closed, lambda_max / lambda_min as elsewhere).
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


def kl_top(R, k):
    lam, V = torch.linalg.eigh(0.5 * (R + R.T))
    lam = lam.clamp_min(1e-12)
    return V[:, torch.argsort(lam - 1 - lam.log(), descending=True)[:k]]


def grad(U, Y):
    T = 0.5 * (U.T @ Y + Y.T @ U)
    G = Y - U @ (U.T @ Y)
    return G @ (torch.eye(T.shape[0], dtype=T.dtype) - torch.linalg.inv(T)), T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream_dir", required=True)
    ap.add_argument("--ks", default="64,256")
    ap.add_argument("--modes", default="step0.03,step0.1,step0.3,win50_0.3,win50_1.0,frozen")
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ks = [int(x) for x in a.ks.split(",")]
    modes = a.modes.split(",")
    files = sorted(glob.glob(os.path.join(a.stream_dir, "step_*.pt")))
    first = torch.load(files[0], map_location="cpu")
    beta = first["curvature_beta"]
    keys = [(i, s) for i in sorted(first["pairs"]) for s in ("A", "B")]
    Q = {k: first["pairs"][k[0]][f"Cd_{k[1]}_before"].float() for k in keys}
    diag = {k: Q[k].diagonal().clone() for k in keys}
    st = {}
    for k in keys:
        s0 = diag[k].clamp_min(1e-30).rsqrt()
        R0 = s0.unsqueeze(1) * Q[k] * s0.unsqueeze(0)
        for kk in ks:
            U0 = kl_top(R0, kk)
            for m in modes:
                st[(k, kk, m)] = {"U": U0.clone(), "Y": R0 @ U0, "n": 0}
    for t, f in enumerate(files):
        recs = torch.load(f, map_location="cpu")["pairs"]
        for k in keys:
            rec = recs[k[0]]
            if k[1] == "A":
                g, Ci = rec["gA"].float(), rec["CBinv"].float()
            else:
                g, Ci = rec["gB"].float().T, rec["CAinv"].float()
            r = Ci.shape[0]
            X = torch.linalg.cholesky(0.5 * (Ci + Ci.T)).T @ g / r ** 0.5
            Q[k].mul_(beta).add_(X.T @ X, alpha=1 - beta)
            diag[k].mul_(beta).add_(X.square().sum(0), alpha=1 - beta)
            Xt = X * diag[k].clamp_min(1e-30).rsqrt().unsqueeze(0)
            for kk in ks:
                for m in modes:
                    s = st[(k, kk, m)]
                    s["Y"].mul_(beta).add_(Xt.T @ (Xt @ s["U"]), alpha=1 - beta)
                    if m.startswith("step"):
                        eta = float(m[4:])
                        G, _ = grad(s["U"], s["Y"])
                        Un = torch.linalg.qr(s["U"] + eta * G)[0]
                        s["Y"] = s["Y"] @ (s["U"].T @ Un)      # carry Y into the new basis (projection approx.)
                        s["U"] = Un
                    elif m.startswith("win"):
                        W, eta = m[3:].split("_")
                        s["n"] += 1
                        if s["n"] % int(W) == 0:
                            G, _ = grad(s["U"], s["Y"])
                            Un = torch.linalg.qr(s["U"] + float(eta) * G)[0]
                            s["Y"] = s["Y"] @ (s["U"].T @ Un)
                            s["U"] = Un
    rows = []
    for k in keys:
        T = damp(Q[k], a.delta)
        ldQ = logdet(T)
        kd = kl_best_scale(T, torch.diag(T.diagonal()), ldQ)
        row = {"pair": k[0], "module": MODS[k[0] % 7], "side": k[1], "d": T.shape[0]}
        sq = diag[k].clamp_min(1e-30).sqrt()
        for kk in ks:
            if kk >= T.shape[0]:
                continue
            fits = {f"oracle{kk}": lowrank(T, kk)}
            for m in modes:
                s = st[(k, kk, m)]
                U = s["U"]
                Tm = 0.5 * (U.T @ s["Y"] + s["Y"].T @ U)
                lam, V = torch.linalg.eigh(Tm)
                lam = lam.clamp_min(a.delta * lam.max())   # same relative floor as the damped Q
                Rh = torch.eye(U.shape[0]) + ((U @ V) * (lam - 1)) @ (U @ V).T
                fits[f"{m}_{kk}"] = sq.unsqueeze(1) * Rh * sq.unsqueeze(0)
            for n, S in fits.items():
                S = 0.5 * (S + S.T)
                try:
                    row[f"{n}_closed"] = 1 - kl_best_scale(T, S, ldQ) / kd
                    row[f"{n}_hi"], row[f"{n}_lo"] = tails(T, S)
                except torch._C._LinAlgError:          # a non-PD estimate is a result: record it
                    row[f"{n}_closed"] = row[f"{n}_hi"] = row[f"{n}_lo"] = float("nan")
        rows.append(row)
        print(json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in row.items()}), flush=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
