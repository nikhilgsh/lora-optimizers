"""One-step geometry of the polar step in the toy of lora_playground/toy/landscape.py, at the initial state (B = 0, A Gaussian).

With B = 0 the merged step is U = -rho polar(M A^T) A, M = Gbar + sqrt(s_m) sigma So^{1/2} Z Sx^{1/2} (momentum-filtered
gradient).  For each rank this script samples (A, Z) and reports
    curv   = <U, H U> / ||U||^2            curvature along the step
    gain   = -<Gbar, U> / ||U||            first-order decrease per unit step length
    gain_R = gain / R,   R = ||Gbar||^2 / tr C
and the same for a step along a Haar-random direction in the adapter's tangent space (dB Gaussian instead of polar).
Usage: python scripts/toy/polar_step_geometry.py --d 128 --alpha 1.0 --R0 0.05
"""
import argparse, math, torch

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=128); ap.add_argument("--alpha", type=float, default=1.0)
ap.add_argument("--m", type=int, default=8); ap.add_argument("--R0", type=float, default=0.05)
ap.add_argument("--beta1", type=float, default=0.9); ap.add_argument("--n", type=int, default=64)
ap.add_argument("--ranks", default="4,8,16,32,64,128"); ap.add_argument("--device", default="cuda")
a = ap.parse_args()
dev = torch.device(a.device); g = torch.Generator(device=dev).manual_seed(0); d = a.d
lam = torch.arange(1, d + 1, device=dev, dtype=torch.float64) ** (-a.alpha); sx = so = lam
Um = torch.linalg.qr(torch.randn(d, a.m, device=dev, generator=g, dtype=torch.float64))[0]
Vm = torch.linalg.qr(torch.randn(d, a.m, device=dev, generator=g, dtype=torch.float64))[0]
Gbar = -(so[:, None] * (Um @ Vm.T) * sx[None, :])                    # mean gradient at W = 0
G2 = Gbar.square().sum(); sigma = (G2 / (a.R0 * sx.sum() * so.sum())).sqrt(); trC = sigma ** 2 * sx.sum() * so.sum()
s_m = (1 - a.beta1) / (1 + a.beta1)
print(f"d {d} alpha {a.alpha} R0 {a.R0}: effective rank of the spectrum (tr S)^2 / tr S^2 = {(sx.sum() ** 2 / sx.square().sum()).item():.1f}, "
      f"tr S / d = {(sx.sum() / d).item():.4f}, tr S^2 / tr S = {(sx.square().sum() / sx.sum()).item():.4f}")
print("rank | polar: curv  gain/R | Gaussian dB: curv  gain/R | curv / (gain/R): polar, Gaussian")
for r in [int(x) for x in a.ranks.split(",")]:
    A = torch.randn(a.n, r, d, device=dev, generator=g, dtype=torch.float64) / math.sqrt(d)
    Z = torch.randn(a.n, d, d, device=dev, generator=g, dtype=torch.float64)
    M = Gbar[None] + math.sqrt(s_m) * sigma * so.sqrt()[None, :, None] * Z * sx.sqrt()[None, None, :]
    X = M @ A.transpose(1, 2)
    Uq, _, Vh = torch.linalg.svd(X, full_matrices=False)
    out = []
    for dB in (Uq @ Vh, X):                                           # polar step; plain (unnormalised) factor gradient
        U = -(dB @ A); nU = U.flatten(1).norm(dim=1)
        curv = (U * (so[None, :, None] * U * sx[None, None, :])).flatten(1).sum(1) / nU ** 2
        gain = -(Gbar[None] * U).flatten(1).sum(1) / nU
        out += [curv.mean().item(), (gain.mean() / (G2 / trC)).item()]
    print(f"{r:4d} | {out[0]:.4f} {out[1]:.4f} | {out[2]:.4f} {out[3]:.4f} | {out[0] / out[1]:.3f} {out[2] / out[3]:.3f}")
