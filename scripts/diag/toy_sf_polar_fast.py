"""Batched GPU version of scripts/diag/toy_sf_polar.py: every (metric, scheme, lr) runs as one batch, float32.

Same model: matrix quadratic L(W) = 1/2 tr((W-W*)^T Ho (W-W*) Hi), rotated Kronecker curvature with per-side spectrum
1 .. 10^-kappa_exp, target weighted toward flat directions by `source`, L(0) = 1; minibatch noise with covariance
c * (Hi kron Ho). Step: M <- mu M + (1-mu) G; D = So polar(So M Si) Si; W <- W - eta D / ||D||_F.
Metrics: identity, diagonal (diag(H)^-1/4), lowrank<k> (exact H^-1/4 on the top-k curvature eigenvectors, diagonal on
the rest), full (H^-1/4). Schemes: raw, avg (uniform average of the last T/2 iterates), decay (linear to 0), and
sf<beta> (gradient at (1-beta) z + beta x, x the uniform average of z from step 1).
Usage: python scripts/diag/toy_sf_polar_fast.py --c 1e-2 [--kappa_exp 5 --source 0.75 --seeds 2]
"""
import argparse
import json
import time

import numpy as np
import torch


def rot(n, g, dev):
    q, r = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).to(dev)


def mpow(R, lam, p):
    return (R * lam ** p) @ R.T


def lowrank_metric(H, R, lam, k):
    V = R[:, :k]
    Pc = torch.eye(H.shape[0], dtype=H.dtype, device=H.device) - V @ V.T
    return (V * lam[:k] ** -0.25) @ V.T + Pc @ torch.diag(torch.diagonal(H) ** -0.25) @ Pc


def polar(X):
    U, _, Vh = torch.linalg.svd(X, full_matrices=False)
    return U @ Vh


def run(a, lrs, seed, dev):
    n, T, c = a.n, a.T, a.c
    g = torch.Generator().manual_seed(seed)
    lam = torch.logspace(0, -a.kappa_exp, n, dtype=torch.float64)
    Ro, Ri = rot(n, g, "cpu"), rot(n, g, "cpu")
    Ho, Hi = mpow(Ro, lam, 1), mpow(Ri, lam, 1)
    Wstar = Ro @ (torch.randn(n, n, generator=g, dtype=torch.float64) * torch.outer(lam, lam) ** (-a.source / 2)) @ Ri.T
    Wstar = Wstar / (0.5 * torch.einsum("ij,ik,km,mj->", Wstar, Ho, Wstar, Hi)).sqrt()
    mets = {"identity": (torch.eye(n, dtype=torch.float64),) * 2,
            "diagonal": (torch.diag(torch.diagonal(Ho) ** -0.25), torch.diag(torch.diagonal(Hi) ** -0.25))}
    for k in a.lowrank:
        mets[f"lowrank{k}"] = (lowrank_metric(Ho, Ro, lam, k), lowrank_metric(Hi, Ri, lam, k))
    mets["full"] = (mpow(Ro, lam, -0.25), mpow(Ri, lam, -0.25))
    schemes = ["raw", "avg", "decay"] + [f"sf{b:g}" for b in a.sf_betas]
    combos = [(m, s, lr) for m in mets for s in schemes for lr in lrs]
    Bn = len(combos)
    f = lambda x: x.to(dev, torch.float32)
    So = torch.stack([f(mets[m][0]) for m, _, _ in combos]); Si = torch.stack([f(mets[m][1]) for m, _, _ in combos])
    eta0 = torch.tensor([float(lr) for _, _, lr in combos], device=dev, dtype=torch.float32).view(Bn, 1, 1)
    beta = torch.tensor([float(s[2:]) if s.startswith("sf") else 0.0 for _, s, _ in combos], device=dev, dtype=torch.float32).view(Bn, 1, 1)
    is_decay = torch.tensor([s == "decay" for _, s, _ in combos], device=dev).view(Bn, 1, 1)
    is_avg = torch.tensor([s == "avg" for _, s, _ in combos], device=dev).view(Bn, 1, 1)
    is_sf = beta > 0
    Ho_, Hi_, Ws = f(Ho), f(Hi), f(Wstar)
    Ho_h, Hi_h = f(mpow(Ro, lam, 0.5)), f(mpow(Ri, lam, 0.5))
    z = torch.zeros(Bn, n, n, device=dev); x = torch.zeros_like(z); M = torch.zeros_like(z)
    gn = torch.Generator(device=dev).manual_seed(1000 + seed)
    for t in range(1, T + 1):
        y = torch.where(is_sf, (1 - beta) * z + beta * x, z)
        Z = torch.randn(1, n, n, device=dev, generator=gn).expand(Bn, n, n)          # same noise for every config
        G = Ho_ @ (y - Ws) @ Hi_ + c ** 0.5 * (Ho_h @ Z @ Hi_h)
        M = a.mu * M + (1 - a.mu) * G
        D = So @ polar(So @ M @ Si) @ Si
        D = D / D.flatten(1).norm(dim=1).view(Bn, 1, 1)
        eta = torch.where(is_decay, eta0 * (1 - (t - 1) / T), eta0)
        z = z - eta * D
        if t > T // 2:
            x = torch.where(is_avg, x + (z - x) / (t - T // 2), x)
        x = torch.where(is_sf, x + (z - x) / (t + 1), x)
    E = torch.where(is_avg | is_sf, x, z) - Ws
    loss = 0.5 * torch.einsum("bij,ik,bkm,mj->b", E, Ho_, E, Hi_)
    out = {}
    for (m, s, lr), v in zip(combos, loss.tolist()):
        out.setdefault((m, s), []).append(v)
    return out, list(mets), schemes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--c", type=float, default=1e-2)
    ap.add_argument("--mu", type=float, default=0.9)
    ap.add_argument("--kappa_exp", type=float, default=5.0)
    ap.add_argument("--source", type=float, default=0.75)
    ap.add_argument("--lowrank", default="4")
    ap.add_argument("--sf_betas", default="0.5,0.75,0.9,0.95")
    ap.add_argument("--lr_min", type=float, default=1e-3)
    ap.add_argument("--lr_max", type=float, default=1e2)
    ap.add_argument("--n_lr", type=int, default=17)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.lowrank = [int(x) for x in a.lowrank.split(",") if x]
    a.sf_betas = [float(x) for x in a.sf_betas.split(",") if x]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lrs = list(np.geomspace(a.lr_min, a.lr_max, a.n_lr))
    t0 = time.time()
    runs = [run(a, lrs, s, dev) for s in range(a.seeds)]
    mets, schemes = runs[0][1], runs[0][2]
    print(f"c {a.c} kappa_exp {a.kappa_exp} source {a.source} T {a.T} seeds {a.seeds} lr {lrs[0]:.0e}..{lrs[-1]:.0e} "
          f"({len(lrs)}) on {dev} in {time.time() - t0:.1f}s")
    res = {}
    best = {}
    for m in mets:
        for s in schemes:
            cur = np.mean([r[0][(m, s)] for r in runs], axis=0)
            i = int(np.argmin(cur))
            best[(m, s)] = (cur[i], lrs[i], i in (0, len(lrs) - 1))
            res[f"{m}/{s}"] = {"best_loss": float(cur[i]), "best_lr": float(lrs[i]), "edge": best[(m, s)][2],
                               "curve": cur.tolist()}
    sf_best = {m: min((best[(m, s)] for s in schemes if s.startswith("sf")), key=lambda v: v[0]) for m in mets}
    print(f"{'metric':10s} " + " ".join(f"{s:>16s}" for s in ["raw", "avg", "decay", "sf(best beta)"]))
    for m in mets:
        cells = [best[(m, s)] for s in ["raw", "avg", "decay"]] + [sf_best[m]]
        print(f"{m:10s} " + " ".join(f"{v[0]:9.3e}@{v[1]:.1e}{'*' if v[2] else ' '}" for v in cells))
    print("(* = best lr at grid edge)")
    if a.out:
        json.dump(dict(args=vars(a), lrs=lrs, res=res), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
