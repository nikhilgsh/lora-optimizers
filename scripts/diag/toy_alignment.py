"""Toy alignment: cos(step, -true gradient) along constant-lr trajectories of toy_sf_polar_fast.py's model, per metric.
Reports the mean cosine over the second half of the run, at each lr, for noise c. Usage: python scripts/diag/toy_alignment.py --c 1e-2"""
import argparse, numpy as np, torch
from toy_sf_polar_fast import rot, mpow, lowrank_metric, polar
ap = argparse.ArgumentParser(); ap.add_argument("--c", type=float, default=1e-2); ap.add_argument("--T", type=int, default=2000)
ap.add_argument("--kappa_exp", type=float, default=5.0); ap.add_argument("--source", type=float, default=0.75); a = ap.parse_args()
dev, n = "cuda", 32
g = torch.Generator().manual_seed(0); lam = torch.logspace(0, -a.kappa_exp, n, dtype=torch.float64)
Ro, Ri = rot(n, g, "cpu"), rot(n, g, "cpu"); Ho, Hi = mpow(Ro, lam, 1), mpow(Ri, lam, 1)
Wstar = Ro @ (torch.randn(n, n, generator=g, dtype=torch.float64) * torch.outer(lam, lam) ** (-a.source / 2)) @ Ri.T
Wstar = Wstar / (0.5 * torch.einsum("ij,ik,km,mj->", Wstar, Ho, Wstar, Hi)).sqrt()
mets = {"identity": (torch.eye(n, dtype=torch.float64),) * 2, "diagonal": (torch.diag(torch.diagonal(Ho) ** -0.25), torch.diag(torch.diagonal(Hi) ** -0.25)),
        "lowrank4": (lowrank_metric(Ho, Ro, lam, 4), lowrank_metric(Hi, Ri, lam, 4)), "full": (mpow(Ro, lam, -0.25), mpow(Ri, lam, -0.25))}
lrs = [0.25, 1.0, 4.0, 16.0]
combos = [(m, lr) for m in mets for lr in lrs]; B = len(combos)
f = lambda x: x.to(dev, torch.float32)
So = torch.stack([f(mets[m][0]) for m, _ in combos]); Si = torch.stack([f(mets[m][1]) for m, _ in combos])
eta = torch.tensor([float(lr) for _, lr in combos], device=dev).view(B, 1, 1)
Ho_, Hi_, Ws, Ho_h, Hi_h = f(Ho), f(Hi), f(Wstar), f(mpow(Ro, lam, 0.5)), f(mpow(Ri, lam, 0.5))
z = torch.zeros(B, n, n, device=dev); M = torch.zeros_like(z); gn = torch.Generator(device=dev).manual_seed(7); cs = []
for t in range(1, a.T + 1):
    Gt = Ho_ @ (z - Ws) @ Hi_                                   # true (noise-free) gradient
    Z = torch.randn(1, n, n, device=dev, generator=gn).expand(B, n, n)
    M = 0.9 * M + 0.1 * (Gt + a.c ** 0.5 * (Ho_h @ Z @ Hi_h))
    D = So @ polar(So @ M @ Si) @ Si; D = D / D.flatten(1).norm(dim=1).view(B, 1, 1)
    if t > a.T // 2:
        cs.append((Gt * D).flatten(1).sum(1) / Gt.flatten(1).norm(dim=1))
    z = z - eta * D
cos = torch.stack(cs).mean(0).tolist()
print(f"noise c {a.c}: mean cos(step, -true grad) over steps T/2..T")
print("metric      " + "  ".join(f"lr {lr:>5g}" for lr in lrs))
for m in mets:
    print(f"{m:10s}  " + "  ".join(f"{cos[i]:8.4f}" for i, (mm, _) in enumerate(combos) if mm == m))
