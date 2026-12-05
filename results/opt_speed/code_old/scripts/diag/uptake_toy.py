"""Toy check of the factor-weight convention used by lora_playground/assumption_ema.py:
for factors whose columns b_k / rows a_k point in uniformly random directions (any norms),
    E ||x||^2 = w ||G||^2,   x = s (B^T G, G A^T),   w = s^2 sum_k (||b_k||^2/d_out + ||a_k||^2/d_in),
so the uptake ratios ||xbar||^2 / (w ||gbar||^2) and E||zeta||^2 / (w E||xi||^2) are 1 in expectation over factor
directions, whatever the gradient's structure. Checked with a structured gradient (low-rank mean + anisotropic
noise) at fixed G, averaging over random factor directions, and with the estimators of assumption_ema.py
(bias-corrected means over n draws). Prints TOY PASS when both mean ratios are within 3 standard errors of 1.
Usage: python scripts/diag/uptake_toy.py
"""
import math

import torch


def main():
    torch.manual_seed(0)
    d_out, d_in, r, s, n = 96, 64, 8, 0.7, 64
    # structured gradient: rank-2 mean, noise with an anisotropic row/column covariance
    U = torch.randn(d_out, 2); V = torch.randn(2, d_in)
    gbar = 0.5 * U @ V / math.sqrt(d_out * d_in) * 10
    Lr = torch.diag(torch.linspace(0.2, 3.0, d_out)); Lc = torch.diag(torch.linspace(0.5, 2.0, d_in))
    G = [gbar + Lr @ torch.randn(d_out, d_in) @ Lc / math.sqrt(d_out * d_in) for _ in range(n)]
    Gm = sum(G) / n
    Exi2 = (sum(g.square().sum() for g in G) - n * Gm.square().sum()) / (n - 1)
    gbar2 = Gm.square().sum() - Exi2 / n
    rm, rn = [], []
    for t in range(400):
        nb = torch.rand(r) * 3 + 0.1; na = torch.rand(r) * 2 + 0.1        # arbitrary factor norms
        B = torch.randn(d_out, r); B = B / B.norm(dim=0) * nb
        A = torch.randn(r, d_in); A = A / A.norm(dim=1, keepdim=True) * na[:, None]
        w = s * s * ((B.square().sum() / d_out) + (A.square().sum() / d_in))
        X = [(s * B.T @ g, s * g @ A.T) for g in G]
        xa = sum(x[0] for x in X) / n; xb = sum(x[1] for x in X) / n
        xm2 = xa.square().sum() + xb.square().sum()
        Ez2 = (sum(x[0].square().sum() + x[1].square().sum() for x in X) - n * xm2) / (n - 1)
        rm.append(((xm2 - Ez2 / n) / (w * gbar2)).item()); rn.append((Ez2 / (w * Exi2)).item())
    ok = True
    for name, v in (("uptake_mean", rm), ("uptake_noise", rn)):
        m = sum(v) / len(v); se = (sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) ** 0.5
        print(f"{name}: mean {m:.4f} +- {se:.4f} over {len(v)} random factor draws")
        ok &= abs(m - 1) < 3 * se + 1e-3
    print("TOY PASS" if ok else "TOY FAIL")


if __name__ == "__main__":
    main()
