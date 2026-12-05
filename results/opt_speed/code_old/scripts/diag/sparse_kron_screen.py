"""Two full-rank, subquadratic structures for the dense metric Q, screened offline.

Q = damped dense metric (structure_kl.damp) from a kl-rotdiag-polar-lora checkpoint.

1. Sparse inverse Cholesky: Q̂ = (L Lᵀ)⁻¹ with L lower triangular and block
   sparse (block size --block). For each block column J keep the diagonal block
   plus the m-1 off-diagonal blocks (below it) with the largest Frobenius norm
   in the DENSE inverse-Cholesky factor chol(Q⁻¹). Values are KL-optimal for
   that pattern (Schäfer, Katzfuss & Owhadi, "Sparse Cholesky factorization by
   Kullback-Leibler minimization"): for column i with pattern rows s (i first),
   L[s, i] = Θ_ss⁻¹ e1 / sqrt(e1ᵀ Θ_ss⁻¹ e1), Θ = Q.
   Scored through W = Lᵀ Q L (the relative spectrum):
       KL at the best scale = 1/2 [d log(tr W / d) - log det W].
2. Sum of Kronecker products (Van Loan & Pitsianis): the diagonally whitened
   Wq = D^-1/2 Q D^-1/2, d = d1 d2 (structure_kl.split), rearranged so that a
   Kronecker product becomes rank one; its rank-K SVD truncation is the best
   K-term Frobenius approximation. Reported: the fraction of Frobenius energy
   captured, and the KL closure of D^1/2 clip(W_K) D^1/2 with W_K's eigenvalues
   floored at 1e-4 * lambda_max (to make it SPD).
closed = 1 - KL/KL_diag throughout; lowrank{k} (structure_kl.lowrank) for reference.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from structure_kl import damp, logdet, lowrank, split  # noqa: E402
from head_tail import kl_best_scale  # noqa: E402
from structured_rotation import bisect_perm  # noqa: E402

MODS = ["q", "k", "v", "o", "gate", "up", "down"]


def kl_from_W(W):
    d = W.shape[0]
    W = 0.5 * (W + W.T)
    ev = torch.linalg.eigvalsh(W)
    return 0.5 * (d * torch.log(ev.sum() / d) - ev.clamp_min(1e-30).log().sum()).item(), ev


def sparse_inv_chol(Q, block, m, Ldense):
    d = Q.shape[0]
    nb = d // block
    norms = torch.zeros(nb, nb, dtype=Q.dtype)
    Lb = Ldense.reshape(nb, block, nb, block)
    norms = Lb.square().sum((1, 3))                     # [I, J] block norms
    L = torch.zeros_like(Q)
    for J in range(nb):
        below = torch.arange(J + 1, nb)
        keep = below[torch.argsort(norms[J + 1:, J], descending=True)[: m - 1]] if m > 1 else below[:0]
        rows_off = torch.cat([torch.arange(I * block, (I + 1) * block) for I in sorted(keep.tolist())]) \
            if keep.numel() else torch.zeros(0, dtype=torch.long)
        for t in range(block):
            i = J * block + t
            s = torch.cat([torch.arange(i, (J + 1) * block), rows_off])
            x = torch.linalg.solve(Q[s][:, s], torch.eye(s.numel(), 1, dtype=Q.dtype).squeeze(1))
            L[s, i] = x / x[0].sqrt()
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pairs", default="0,3,4,6,49,52,53,55")
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--ms", default="2,4,8,16,32")
    ap.add_argument("--Ks", default="1,2,4,8,16,32")
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--perm", default="none", choices=["none", "bisect"],
                    help="reorder coordinates before choosing the block pattern "
                         "(structured_rotation.bisect_perm, groups of --block); all metrics are "
                         "permutation-invariant")
    ap.add_argument("--sides", default=None, help="only these module_side labels, e.g. q_A,o_B")
    ap.add_argument("--no_kron", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ps = torch.load(os.path.join(a.ckpt, "optimizer.pt"), map_location="cpu",
                    weights_only=False, mmap=True)["pair_state"]
    rows = []
    for i in [int(x) for x in a.pairs.split(",")]:
        for side in ("A", "B"):
            t0 = time.time()
            if a.sides and f"{MODS[i % 7]}_{side}" not in a.sides.split(","):
                continue
            Q = damp(ps[i][f"Cd_{side}"].float(), a.delta).double()
            if a.perm == "bisect":
                pi = bisect_perm(Q, a.block)
                Q = Q[pi][:, pi]
            d = Q.shape[0]
            ldQ = logdet(Q)
            Dm = Q.diagonal()
            kd = kl_best_scale(Q, torch.diag(Dm), ldQ)
            row = {"pair": i, "module": MODS[i % 7], "side": side, "d": d}
            for k in (64, 256):
                row[f"lowrank{k}_closed"] = 1 - kl_best_scale(Q, lowrank(Q, k), ldQ) / kd
            # 1. sparse inverse Cholesky
            Ld = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Q)))
            for m in [int(x) for x in a.ms.split(",")]:
                if m > d // a.block:
                    continue
                L = sparse_inv_chol(Q, a.block, m, Ld)
                kl, ev = kl_from_W(L.T @ Q @ L)
                ev = ev / ev.mean()
                row[f"sic{m}_closed"] = 1 - kl / kd
                row[f"sic{m}_hi"], row[f"sic{m}_lo"] = ev.max().item(), ev.min().item()
                row[f"sic{m}_frac_of_dense"] = (L != 0).sum().item() / (d * d)
            # 2. sum of Kronecker products on the whitened metric
            if a.no_kron:
                row["sec"] = round(time.time() - t0, 1)
                rows.append(row)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
                continue
            d1, d2 = split(d)
            s = Dm.rsqrt()
            Wq = s.unsqueeze(1) * Q * s.unsqueeze(0)
            Rm = Wq.reshape(d1, d2, d1, d2).permute(0, 2, 1, 3).reshape(d1 * d1, d2 * d2)
            U, S, Vh = torch.linalg.svd(Rm, full_matrices=False)
            e = S.square().cumsum(0) / S.square().sum()
            row["split"] = [d1, d2]
            for K in [int(x) for x in a.Ks.split(",")]:
                row[f"kron{K}_energy"] = e[K - 1].item()
                WK = ((U[:, :K] * S[:K]) @ Vh[:K]).reshape(d1, d1, d2, d2).permute(0, 2, 1, 3).reshape(d, d)
                lam, V = torch.linalg.eigh(0.5 * (WK + WK.T))
                lam = lam.clamp_min(1e-4 * lam.max())
                Qh = (Dm.sqrt().unsqueeze(1) * ((V * lam) @ V.T) * Dm.sqrt().unsqueeze(0))
                row[f"kron{K}_closed"] = 1 - kl_best_scale(Q, Qh, ldQ) / kd
            row["sec"] = round(time.time() - t0, 1)
            rows.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
