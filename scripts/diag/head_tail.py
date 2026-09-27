"""Head + projected-diagonal tail: Q̂ = U Λ Uᵀ + P⊥ D P⊥, P⊥ = I - U Uᵀ.

U (d x k) = eigenvectors of the damped dense metric Q (structure_kl.damp) and Λ
their eigenvalues; D = diag(P⊥ Q P⊥), the coordinatewise curvature of the tail.
Q̂ U = U Λ exactly, and on the complement Q̂ acts as P⊥ D P⊥, so
    Q̂⁻¹ = U Λ⁻¹ Uᵀ + K_D,  K_D = D⁻¹ - D⁻¹U (UᵀD⁻¹U)⁻¹ UᵀD⁻¹,
which needs O(dk + d) state. Offline it is formed densely to score it.

Head choice:
  top   the k largest eigenvalues of Q
  kl    the k eigenvectors of the diagonally whitened D_Q^-1/2 Q D_Q^-1/2 with the
        largest KL mass lam - 1 - log lam (the structure_kl.lowrank ranking), mapped
        back and orthonormalised (U = qr(D_Q^1/2 V))
References: diag, lowrank{k} (diag + rank-k, structure_kl.lowrank), flat{k}
(top-k head + isotropic tail at the tail's mean eigenvalue: the metric of the
basis_split_k training arm, scored as a single metric).
Reported: closed = 1 - KL/KL_diag, and lambda_max / lambda_min of the relative
spectrum at the KL-optimal scale (structured_rotation.tails).
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from structure_kl import damp, logdet, lowrank  # noqa: E402
from structured_rotation import tails  # noqa: E402

MODS = ["q", "k", "v", "o", "gate", "up", "down"]


def head_tail(Q, U, lam):
    P = torch.eye(Q.shape[0], device=Q.device) - U @ U.T
    D = (P * (Q @ P)).sum(0)           # diag(P⊥ Q P⊥)
    return (U * lam) @ U.T + (P * D) @ P


def kl_best_scale(Q, S, ldQ):
    d = Q.shape[0]
    L = torch.linalg.cholesky(0.5 * (S + S.T))
    tr = torch.cholesky_solve(Q, L).diagonal().sum()
    return 0.5 * (d * torch.log(tr / d) + 2 * L.diagonal().log().sum() - ldQ).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--layers", default="0,7")
    ap.add_argument("--ks", default="64,256")
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    ps = torch.load(os.path.join(a.ckpt, "optimizer.pt"), map_location="cpu",
                    weights_only=False, mmap=True)["pair_state"]
    rows = []
    for Lyr in [int(x) for x in a.layers.split(",")]:
        for mi, m in enumerate(MODS):
            for side in ("A", "B"):
                t0 = time.time()
                Q = damp(ps[7 * Lyr + mi][f"Cd_{side}"].to(dev).float(), a.delta)
                d = Q.shape[0]
                ldQ = logdet(Q)
                ev, V = torch.linalg.eigh(Q)
                sq = Q.diagonal().rsqrt()
                wl, WV = torch.linalg.eigh(sq.unsqueeze(1) * Q * sq.unsqueeze(0))
                wl = wl.clamp_min(1e-12); wl = wl / wl.log().mean().exp()
                kl_order = torch.argsort(wl - 1 - wl.log(), descending=True)
                fits = {"diag": torch.diag(Q.diagonal())}
                for k in [int(x) for x in a.ks.split(",")]:
                    if k >= d:
                        continue
                    top = torch.argsort(ev, descending=True)[:k]
                    U = V[:, top]
                    fits[f"top{k}"] = head_tail(Q, U, ev[top])
                    Uk = torch.linalg.qr(Q.diagonal().sqrt().unsqueeze(1) * WV[:, kl_order[:k]])[0]
                    fits[f"kl{k}"] = head_tail(Q, Uk, (Uk * (Q @ Uk)).sum(0))
                    fits[f"lowrank{k}"] = lowrank(Q, k)
                    tail = torch.ones(d, dtype=torch.bool, device=dev); tail[top] = False
                    lam = ev.clone(); lam[tail] = ev[tail].mean()
                    fits[f"flat{k}"] = (V * lam) @ V.T
                kd = kl_best_scale(Q, fits["diag"], ldQ)
                row = {"layer": Lyr, "member": f"{m}_{side}", "d": d}
                for n, S in fits.items():
                    row[f"{n}_closed"] = 1 - kl_best_scale(Q, S, ldQ) / kd
                    row[f"{n}_hi"], row[f"{n}_lo"] = tails(Q, 0.5 * (S + S.T))
                row["sec"] = round(time.time() - t0, 1)
                rows.append(row)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
