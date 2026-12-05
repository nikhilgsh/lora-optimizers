"""Toy: does schedule-free (SF) evaluation lift the lr cap of a normalized (polar) step, and does a better metric
gain more from it than a diagonal one?

Matrix quadratic L(W) = 1/2 tr((W - W*)^T Ho (W - W*) Hi), Ho = Ro diag(a) Ro^T, Hi = Ri diag(b) Ri^T (random
rotations, spectra log-spaced 1 .. 1e-3). Minibatch gradient G = Ho (W - W*) Hi + sqrt(c) Ho^1/2 Z Hi^1/2 (noise
covariance proportional to the curvature, as measured in the LoRA model). Step (DiMuon/PoLoRA-like):
M <- mu M + (1 - mu) G;  D = So polar(So M Si) Si;  W <- W - eta D / ||D||_F   (fixed step length eta).
Metrics (oracle): identity (Muon), diagonal (So = diag(Ho)^-1/4), full (So = Ho^-1/4).
Schemes, final loss after T steps:
  raw     constant eta, loss at the iterate
  avg     same trajectory, loss at the uniform average of the last T/2 iterates (no feedback)
  sf      schedule-free: gradient at y = (1-beta) z + beta x, step z, x <- uniform average of z; loss at x
  decay   linear decay of eta to 0, loss at the iterate
Usage: python scripts/diag/toy_sf_polar.py [--n 32 --T 2000 --c 1e-2 --seeds 3]
"""
import argparse
import json

import numpy as np
import torch


def rot(n, g):
    q, r = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
    return q * torch.sign(torch.diagonal(r))


def mpow(R, lam, p):
    return (R * lam ** p) @ R.T


def lowrank_metric(H, R, lam, k):
    """Rank-k analogue of the low-rank PoLoRA metric: exact H^-1/4 on the top-k curvature eigenvectors, the
    diagonal metric diag(H)^-1/4 on their orthogonal complement."""
    V = R[:, :k]                                      # lam is sorted descending, so R[:, :k] are the top-k
    Pc = torch.eye(H.shape[0], dtype=H.dtype) - V @ V.T
    return (V * lam[:k] ** -0.25) @ V.T + Pc @ torch.diag(torch.diagonal(H) ** -0.25) @ Pc


def polar(X):
    U, _, Vh = torch.linalg.svd(X, full_matrices=False)
    return U @ Vh


def run(n, T, c, lrs, seed, mu=0.9, kappa_exp=3.0, source=0.0, sf_betas=(0.9,), schemes=("raw", "avg", "sf", "decay")):
    g = torch.Generator().manual_seed(seed)
    a = torch.logspace(0, -kappa_exp, n, dtype=torch.float64)
    b = torch.logspace(0, -kappa_exp, n, dtype=torch.float64)
    Ro, Ri = rot(n, g), rot(n, g)
    Ho, Hi = mpow(Ro, a, 1), mpow(Ri, b, 1)
    Ho_h, Hi_h = mpow(Ro, a, 0.5), mpow(Ri, b, 0.5)
    # target: entries in the curvature eigenbasis scaled by (a_i b_j)^(-source/2) (source > 0 puts more of W* along flat directions)
    Wstar = Ro @ (torch.randn(n, n, generator=g, dtype=torch.float64) * torch.outer(a, b) ** (-source / 2)) @ Ri.T
    L0 = 0.5 * torch.einsum("ij,ik,km,mj->", Wstar, Ho, Wstar, Hi)
    Wstar = Wstar / L0.sqrt()                                  # initial loss L(0) = 1 in every configuration
    metrics = {"identity": (torch.eye(n, dtype=torch.float64),) * 2,
               "diagonal": (torch.diag(torch.diagonal(Ho) ** -0.25), torch.diag(torch.diagonal(Hi) ** -0.25)),
               "lowrank4": (lowrank_metric(Ho, Ro, a, 4), lowrank_metric(Hi, Ri, b, 4)),
               "full": (mpow(Ro, a, -0.25), mpow(Ri, b, -0.25))}
    L = len(lrs)
    eta0 = torch.tensor(lrs, dtype=torch.float64).view(L, 1, 1)

    def loss(W):
        E = W - Wstar
        return 0.5 * torch.einsum("lij,ik,lkm,mj->l", E, Ho, E, Hi)

    def grad(W, gen):
        Z = torch.randn(W.shape, generator=gen, dtype=torch.float64)
        return Ho @ (W - Wstar) @ Hi + c ** 0.5 * (Ho_h @ Z @ Hi_h)

    out = {}
    for mname, (So, Si) in metrics.items():
        names = [sch for sch in schemes if sch != "sf"] + ([f"sf{b:g}" for b in sf_betas] if "sf" in schemes else [])
        for scheme in names:
            beta = float(scheme[2:]) if scheme.startswith("sf") else 0.0
            gen = torch.Generator().manual_seed(1000 + seed)        # same noise stream across metrics / schemes
            z = torch.zeros(L, n, n, dtype=torch.float64)
            x = z.clone(); M = torch.zeros_like(z)
            for t in range(1, T + 1):
                yv = (1 - beta) * z + beta * x if scheme.startswith("sf") else z
                M = mu * M + (1 - mu) * grad(yv, gen)
                D = So @ polar(So @ M @ Si) @ Si
                D = D / D.flatten(1).norm(dim=1).view(L, 1, 1)
                eta = eta0 * ((1 - (t - 1) / T) if scheme == "decay" else 1.0)
                z = z - eta * D
                if scheme.startswith("sf"):
                    x = x + (z - x) / (t + 1)
                elif t > T // 2:                                  # avg: uniform tail average, last half
                    x = x + (z - x) / (t - T // 2)
            fin = loss(x if (scheme == "avg" or scheme.startswith("sf")) else z)
            out[(mname, scheme)] = fin.numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--c", type=float, default=1e-2)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--kappa_exp", type=float, default=3.0, help="per-side spectrum 1 .. 10^-kappa_exp")
    ap.add_argument("--source", type=float, default=0.0)
    ap.add_argument("--sf_betas", default="0.9")
    ap.add_argument("--lr_min", type=float, default=3e-4)
    ap.add_argument("--lr_max", type=float, default=1e1)
    ap.add_argument("--n_lr", type=int, default=17)
    ap.add_argument("--schemes", default="raw,avg,sf,decay")
    a = ap.parse_args()
    lrs = list(np.geomspace(a.lr_min, a.lr_max, a.n_lr))
    runs = [run(a.n, a.T, a.c, lrs, s, kappa_exp=a.kappa_exp, source=a.source,
                sf_betas=[float(x) for x in a.sf_betas.split(",")], schemes=a.schemes.split(",")) for s in range(a.seeds)]
    keys = runs[0].keys()
    res = {}
    print(f"n {a.n} T {a.T} noise c {a.c} kappa_exp {a.kappa_exp} source {a.source} seeds {a.seeds}; lr grid {lrs[0]:.1e}..{lrs[-1]:.1e} ({len(lrs)} pts)")
    for k in keys:
        m = np.mean([r[k] for r in runs], axis=0)
        i = int(np.argmin(m))
        edge = " (grid edge)" if i in (0, len(lrs) - 1) else ""
        res["/".join(k)] = {"best_loss": float(m[i]), "best_lr": float(lrs[i]), "curve": m.tolist()}
        print(f"{k[0]:9s} {k[1]:6s} best loss {m[i]:.4e} at lr {lrs[i]:.2e}{edge}")
    if a.out:
        json.dump(dict(args=vars(a), lrs=lrs, res=res), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
