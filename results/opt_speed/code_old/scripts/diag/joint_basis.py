"""Can one dense orthogonal basis serve every metric living in the same feature space?

For a group of dense metrics {Q_j} over the same coordinates (e.g. the d_model
input sides of q/k/v in one layer), fit ONE orthogonal R and a free diagonal
per member, Q̂_j = R diag(q_j) Rᵀ with q_j = diag(RᵀQ_jR), by minimizing

    F(R) = sum_j sum_i log (RᵀQ_jR)_ii          (= sum_j 2 KL(Q_j || Q̂_j) + const)

with Riemannian gradient steps on O(d) (QR retraction, Armijo backtracking),
started from the eigenvectors of the members' mean. Q_j is the damped dense
statistic (structure_kl.damp) from a kl-rotdiag-polar-lora checkpoint.

Reported per member: closed = 1 - KL/KL_diag and the tails of the relative
spectrum (lambda_max / lambda_min at the KL-optimal scale, structured_rotation.tails) for
  mean      eigenbasis of the group mean (no refinement)
  joint     refined shared basis
  borrow    eigenbasis of the OTHER members' mean (a basis that never saw Q_j)
  lowrank256  reference (structure_kl.lowrank)
A member's own eigenbasis closes 1.0 by construction.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from structure_kl import basis_refit, damp, logdet, lowrank  # noqa: E402
from structured_rotation import tails  # noqa: E402

MODS = ["q", "k", "v", "o", "gate", "up", "down"]
GROUPS = {
    "attn_in": [("q", "A"), ("k", "A"), ("v", "A")],
    "mlp_in": [("gate", "A"), ("up", "A")],
    "resid_out": [("o", "B"), ("down", "B")],
    "all_dmodel": [("q", "A"), ("k", "A"), ("v", "A"), ("gate", "A"), ("up", "A"), ("o", "B"), ("down", "B")],
    "mlp_channel": [("gate", "B"), ("up", "B"), ("down", "A")],
}


def F(Qs, R):
    tot, grads = 0.0, torch.zeros_like(R)
    for Q in Qs:
        QR = Q @ R
        q = (R * QR).sum(0).clamp_min(1e-30)
        tot += q.log().sum().item()
        grads += 2 * QR / q
    return tot, grads


def joint_fit(Qs, R, iters, tol=1e-6):
    val, E = F(Qs, R)
    eta = 1.0
    for _ in range(iters):
        A = R.T @ E
        A = 0.5 * (A - A.T)                       # Riemannian gradient (skew, in R's frame)
        gnorm2 = A.square().sum().item()
        if gnorm2 < 1e-20:
            break
        while True:
            Rn, sgn = torch.linalg.qr(R - eta * (R @ A))
            Rn = Rn * torch.sign(torch.diagonal(sgn)).unsqueeze(0)
            vn, En = F(Qs, Rn)
            if vn <= val - 1e-4 * eta * gnorm2 or eta < 1e-8:
                break
            eta *= 0.5
        if val - vn < tol * abs(val):
            R, val = Rn, vn
            break
        R, val, E = Rn, vn, En
        eta *= 2.0
    return R


def metrics(Q, S, ldQ, kl_diag):
    d = Q.shape[0]
    Lc = torch.linalg.cholesky(S)
    tr = torch.cholesky_solve(Q, Lc).diagonal().sum()
    kl = 0.5 * (d * torch.log(tr / d) + 2 * Lc.diagonal().log().sum() - ldQ).item()
    hi, lo = tails(Q, S)
    return {"closed": 1 - kl / kl_diag, "hi": hi, "lo": lo}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--layers", default="0,7")
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    ps = torch.load(os.path.join(a.ckpt, "optimizer.pt"), map_location="cpu",
                    weights_only=False, mmap=True)["pair_state"]
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        for g in a.groups.split(","):
            t0 = time.time()
            members = GROUPS[g]
            Qs = [damp(ps[7 * L + MODS.index(m)][f"Cd_{s}"].to(dev).float(), a.delta) for m, s in members]
            d = Qs[0].shape[0]
            assert all(Q.shape[0] == d for Q in Qs), (g, [Q.shape for Q in Qs])
            mean_R = torch.linalg.eigh(sum(Qs) / len(Qs))[1]
            R = joint_fit(Qs, mean_R.clone(), a.iters)
            for j, ((m, s), Q) in enumerate(zip(members, Qs)):
                ldQ = logdet(Q)
                Dg = torch.diag(Q.diagonal())
                Lc = torch.linalg.cholesky(Dg)
                kl_diag = 0.5 * (d * torch.log(torch.cholesky_solve(Q, Lc).diagonal().sum() / d)
                                 + 2 * Lc.diagonal().log().sum() - ldQ).item()
                others = [Qk for k, Qk in enumerate(Qs) if k != j]
                fits = {"mean": basis_refit(Q, mean_R), "joint": basis_refit(Q, R),
                        "lowrank256": lowrank(Q, 256)}
                if others:
                    fits["borrow"] = basis_refit(Q, torch.linalg.eigh(sum(others) / len(others))[1])
                row = {"layer": L, "group": g, "member": f"{m}_{s}", "d": d, "n": len(Qs)}
                for n, S in fits.items():
                    for k, v in metrics(Q, S, ldQ, kl_diag).items():
                        row[f"{n}_{k}"] = v
                row["sec"] = round(time.time() - t0, 1)
                rows.append(row)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
