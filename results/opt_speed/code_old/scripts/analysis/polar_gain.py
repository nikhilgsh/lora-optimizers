"""Does the exact polar map's selectivity follow (1+q)^(-1/2)? (Test of eq. (15) without assumption (D4),
docs/notes/sstar_rank_invariance.md.)

Synthetic step input z = xbar + eta in R^{r x d}: a mean xbar = mu * U_mu V_mu^T occupying d_mu units with equal
weight, and Gaussian noise eta with i.i.d. entries (all r units). With F(z) = polar(z) = U V^T (exact, via SVD):
  gain along the mean   g_mu    = <xbar, E F(xbar + eta)> / ||xbar||^2        (secant gain, D.1 (10))
  gain on the noise     g_sigma = E <eta, F(xbar + eta)> / E ||eta||^2        (Stein: tr(QK)/trQ, (11))
  G = g_mu / g_sigma,   q = (||xbar||^2 / d_mu) / (E||eta||^2 / d_sigma),  d_sigma = r (noise fills the units).
Prediction of (15): G = (1+q)^(-1/2) times a constant (for d_mu << d_sigma); so ln G vs ln(1+q) has slope -1/2.
Prints the fitted slope per (r, d_mu) and the deviation of G * (1+q)^(1/2) from constant.
"""
import math

import torch

torch.manual_seed(0)
d, draws = 256, 200
for r in (16, 64):
    for d_mu in (1, 2):
        rows = []
        Uq = torch.linalg.qr(torch.randn(r, d_mu, dtype=torch.float64))[0]
        Vq = torch.linalg.qr(torch.randn(d, d_mu, dtype=torch.float64))[0]
        for mu in [0.03, 0.1, 0.3, 1, 3, 10, 30]:
            xbar = mu * math.sqrt(d / d_mu) * Uq @ Vq.T                 # per-unit mean energy ~ mu^2 * d
            num = den = 0.0
            Fm = torch.zeros(r, d, dtype=torch.float64)
            for _ in range(draws):
                eta = torch.randn(r, d, dtype=torch.float64)
                U, _, Vh = torch.linalg.svd(xbar + eta, full_matrices=False)
                F = U @ Vh
                Fm += F / draws
                num += (eta * F).sum().item(); den += eta.square().sum().item()
            g_mu = (xbar * Fm).sum().item() / xbar.square().sum().item()
            g_sig = num / den
            q = (xbar.square().sum().item() / d_mu) / (den / draws / r)
            rows.append((q, g_mu / g_sig))
        qs = torch.tensor([x[0] for x in rows], dtype=torch.float64); Gs = torch.tensor([x[1] for x in rows], dtype=torch.float64)
        sel = qs > 1
        slope = torch.linalg.lstsq(torch.stack([torch.log1p(qs[sel]), torch.ones(int(sel.sum()), dtype=torch.float64)], 1),
                                   torch.log(Gs[sel])[:, None]).solution[0].item()
        c = Gs * torch.sqrt(1 + qs)
        print(f"r={r} d_mu={d_mu}: slope of ln G vs ln(1+q) for q>1: {slope:+.3f} (prediction -0.5); "
              f"G*(1+q)^0.5 range {c.min().item():.2f}..{c.max().item():.2f}")
        for q, G in rows:
            print(f"    q={q:9.3f}  G={G:.4f}  (1+q)^-1/2={1/math.sqrt(1+q):.4f}")
