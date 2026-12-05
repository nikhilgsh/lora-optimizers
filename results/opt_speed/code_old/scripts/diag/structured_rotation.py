"""Structured eigenbasis + free spectrum: how close does Q̂ = R diag(q) Rᵀ get to the dense metric?

Truth: the dense statistic Cd_A / Cd_B in a kl-rotdiag-polar-lora checkpoint,
damped as the optimizer damps it (structure_kl.damp). For an orthogonal R the
KL-optimal spectrum is q_i = (RᵀQR)_ii, and then

    KL(Q || Q̂) = 1/2 [ sum_i log (RᵀQR)_ii - log det Q ],

so R is fitted by minimizing f(R) = sum_i log (RᵀQR)_ii over the structured
family (Adam on skew generators, blocks = matrix_exp(S - Sᵀ)). R = I is the
diagonal PoLoRA metric, so every fit started at I is no worse than diagonal.

Families, d = m*b (m = structure_kl.split(d)[0]):
  kron      R = U ⊗ V, U in O(m), V in O(b)                 [m² + b² + d]
  monarch   R = B1 · B2, B1 = blockdiag of m dense b×b blocks on contiguous
            coordinates, B2 = blockdiag of b dense m×m blocks on the strided
            groups {j, j+b, j+2b, ...}                        [m b² + b m² + d]
Both are initialised at I and, separately, greedily (kron: eigenbasis of the
Kronecker MLE fit, as structure_kl's kronbasis; monarch: block eigenvectors,
stage by stage); the better of the two fits is reported.

Reported per side: closed = 1 - KL/KL_diag, and both tails of the relative
spectrum W = Q̂^-1/2 Q Q̂^-1/2 at the KL-optimal scale (mean eigenvalue 1):
gamma_hi = lambda_max (worst underestimated direction), gamma_lo = lambda_min.
Reference rows: diag, lowrank64, lowrank256 (structure_kl.lowrank) and stale
(dense eigenbasis of --ckpt_basis, diagonal refit on this one).
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from structure_kl import basis_refit, damp, kron_fit, logdet, lowrank, split  # noqa: E402


def bisect_perm(Q, b):
    """Balanced grouping of correlated coordinates: recursive spectral bisection
    of the graph with weights |corr(Q)|, split at the median of the Fiedler
    vector until groups have b coordinates. Groups come out contiguous, so
    Monarch's stage-1 blocks are the groups."""
    s = Q.diagonal().rsqrt()
    W = (s.unsqueeze(1) * Q * s.unsqueeze(0)).abs()
    W.fill_diagonal_(0)

    def split(idx):
        if idx.numel() <= b:
            return [idx]
        Ws = W[idx][:, idx]
        L = torch.diag(Ws.sum(1)) - Ws
        fied = torch.linalg.eigh(L)[1][:, 1]
        order = idx[torch.argsort(fied)]
        h = idx.numel() // 2
        return split(order[:h]) + split(order[h:])

    return torch.cat(split(torch.arange(Q.shape[0], device=Q.device)))


def f_R(Q, R):
    return (R * (Q @ R)).sum(0).clamp_min(1e-30).log().sum()


def tails(Q, S):
    L = torch.linalg.cholesky(S)
    W = torch.linalg.solve_triangular(L, torch.linalg.solve_triangular(L, Q, upper=False).T, upper=False)
    ev = torch.linalg.eigvalsh(0.5 * (W + W.T))
    ev = ev / ev.mean()
    return ev.max().item(), ev.min().item()


def orth(S):
    return torch.linalg.matrix_exp(S - S.transpose(-1, -2))


def build(kind, gens, m, b, U0, V0):
    if kind == "kron":
        return torch.kron(U0 @ orth(gens[0]), V0 @ orth(gens[1]))
    B1 = torch.block_diag(*(U0 @ orth(gens[0])))           # m blocks b x b, contiguous
    blocks2 = V0 @ orth(gens[1])                            # b blocks m x m, strided
    d = m * b
    idx = torch.arange(d, device=blocks2.device).reshape(m, b).T   # row j = {j, j+b, ...}
    B2 = torch.zeros(d, d, device=blocks2.device, dtype=blocks2.dtype)
    B2[idx.unsqueeze(2), idx.unsqueeze(1)] = blocks2
    return B1 @ B2


def greedy_init(kind, Q, m, b):
    dev, dt = Q.device, Q.dtype
    if kind == "kron":
        Q1, Q2 = kron_fit(Q, m, b)
        return torch.linalg.eigh(Q1)[1], torch.linalg.eigh(Q2)[1]
    Qb = Q.reshape(m, b, m, b)
    U1 = torch.linalg.eigh(torch.stack([Qb[i, :, i, :] for i in range(m)]))[1]
    B1 = torch.block_diag(*U1)
    Q1 = (B1.T @ Q @ B1).reshape(m, b, m, b)
    U2 = torch.linalg.eigh(torch.stack([Q1[:, j, :, j] for j in range(b)]))[1]
    return U1, U2


def fit(kind, Q, m, b, init, steps, lr):
    dev, dt = Q.device, Q.dtype
    shapes = [(m, m), (b, b)] if kind == "kron" else [(m, b, b), (b, m, m)]
    if init == "greedy":
        U0, V0 = greedy_init(kind, Q, m, b)
    else:
        U0, V0 = (torch.eye(s[-1], device=dev, dtype=dt).expand(*s).clone() for s in shapes)
    gens = [torch.zeros(s, device=dev, dtype=dt, requires_grad=True) for s in shapes]
    opt = torch.optim.Adam(gens, lr=lr)
    best, best_R = float("inf"), None
    for t in range(steps + 1):
        R = build(kind, gens, m, b, U0, V0)
        loss = f_R(Q, R)
        if loss.item() < best:
            best, best_R = loss.item(), R.detach()
        if t == steps:
            break
        opt.zero_grad()
        (loss / Q.shape[0]).backward()
        opt.step()
    return best_R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ckpt_basis", default=None)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-2)
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--perm", default="none", choices=["none", "bisect"],
                    help="reorder coordinates before fitting (all reported metrics are permutation-invariant)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    load = lambda c: torch.load(os.path.join(c, "optimizer.pt"), map_location="cpu",
                                weights_only=False, mmap=True)["pair_state"]
    ps = load(a.ckpt)
    pb = load(a.ckpt_basis) if a.ckpt_basis else None
    rows = []
    for i in [int(x) for x in a.pairs.split(",")]:
        for side in ("A", "B"):
            t0 = time.time()
            Q = damp(ps[i][f"Cd_{side}"].to(dev).float(), a.delta)
            d = Q.shape[0]
            m, b = split(d)
            if a.perm == "bisect":
                pi = bisect_perm(Q, b)
                Q = Q[pi][:, pi]
            ldQ = logdet(Q)
            fits = {"diag": torch.diag(Q.diagonal()), "lowrank64": lowrank(Q, 64), "lowrank256": lowrank(Q, 256)}
            if pb is not None:
                Qo = damp(pb[i][f"Cd_{side}"].to(dev).float(), a.delta)
                fits["stale"] = basis_refit(Q, torch.linalg.eigh(Qo)[1])
            row = {"pair": i, "side": side, "d": d, "split": [m, b]}
            for kind in ("kron", "monarch"):
                cands = {init: fit(kind, Q, m, b, init, a.steps, a.lr) for init in ("identity", "greedy")}
                vals = {init: f_R(Q, R).item() for init, R in cands.items()}
                init = min(vals, key=vals.get)
                row[f"{kind}_init"] = init
                fits[kind] = basis_refit(Q, cands[init])
            kl = {}
            for n, S in fits.items():
                # KL at the best overall scale (structure_kl.kl); exact for q refit in an orthogonal basis.
                Lc = torch.linalg.cholesky(S)
                tr = torch.cholesky_solve(Q, Lc).diagonal().sum()
                kl[n] = 0.5 * (d * torch.log(tr / d) + 2 * Lc.diagonal().log().sum() - ldQ).item()
                hi, lo = tails(Q, S)
                row[f"{n}_gamma_hi"], row[f"{n}_gamma_lo"] = hi, lo
            for n in fits:
                row[f"{n}_closed"] = 1 - kl[n] / kl["diag"]
            row["sec"] = round(time.time() - t0, 1)
            rows.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
