"""Independent CPU checks for results/theta_audit/audit.md.
Run: PYTHONPATH=<worktree> python results/theta_audit/checks.py"""
import numpy as np
from scipy.optimize import minimize
from lora_playground import window_noise as wn

W, NU = 40, 0.0706
print("== A. G, its log-slope, and the marginal factor Gt = G + z G'/2 (d/dy of y^2 G(y h) / (2 y)) ==")
zs = np.array([1e-3, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
G = wn.G(zs, W)
eps = 1e-4
Gp = (wn.G(zs * (1 + eps), W) - wn.G(zs * (1 - eps), W)) / (2 * eps * zs)
Gt = G + 0.5 * zs * Gp
for z, g, gt in zip(zs, G, Gt):
    print(f"z={z:7.3f}  G={g:.4f}  Gt={gt:.4f}  Gt/G={gt / g:.3f}  zG={z * g:.4f}")
print("G(0,W)=", wn.G(1e-9, W)[0], " G(0,400)=", wn.G(1e-9, 400)[0], " G(0,4000)=", wn.G(1e-9, 4000)[0])

print("\n== B. stationary window: noise cost - restoring credit = 0 for every z (so the window objective has no noise term) ==")
Rr = wn.restoring(zs, W)
print("max |Rr - z W G/2| / (z W G/2):", np.nanmax(np.abs(Rr - 0.5 * zs * W * G) / (0.5 * zs * W * G)))

print("\n== C. per-side KKT with z-dependent G: derivation's fixed point (G frozen) vs Gt fixed point vs exact optimum ==")
rng = np.random.default_rng(0)
k = 12
n = np.exp(rng.uniform(np.log(0.05), np.log(20), k))   # noise variances
sig = 0.3                                             # flat SNR
s2 = sig * n
rc = 1.0
h = n / rc                                            # A3
for budget in (1.0, 3.0, 8.0):
    def obj(y):
        z = y * h
        return -(y * s2 - 0.5 * y ** 2 * n * h * wn.G(np.clip(z, 1e-9, 13.0), W)).sum()
    cons = {"type": "eq", "fun": lambda y: (y ** 2 * (NU * n + s2)).sum() - budget}
    best = None
    for trial in range(6):
        y0 = np.abs(rng.normal(size=k)) * np.sqrt(budget / (NU * n + s2).sum())
        res = minimize(obj, y0, constraints=[cons], bounds=[(0, 13.0 / hh) for hh in h], method="SLSQP",
                       options={"maxiter": 2000, "ftol": 1e-14})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    yopt = best.x

    def fixed_point(use_tilde):
        y = np.sqrt(budget / (NU * n + s2).sum()) * np.ones(k)
        for _ in range(400):
            z = np.clip(y * h, 1e-9, 13.0)
            g = wn.G(z, W)
            if use_tilde:
                gp = (wn.G(z * 1.0001, W) - wn.G(z * 0.9999, W)) / (0.0002 * z)
                g = g + 0.5 * z * gp
            lo, hi = -np.min(n * h * g / (NU * n + s2)) * (1 - 1e-9), 1e6
            for _ in range(200):
                mu = 0.5 * (lo + hi)
                yy = s2 / (n * h * g + mu * (NU * n + s2))
                if (yy ** 2 * (NU * n + s2)).sum() > budget:
                    lo = mu
                else:
                    hi = mu
            y = 0.5 * y + 0.5 * yy
        return y
    yd, yt = fixed_point(False), fixed_point(True)
    f = lambda y: -obj(y)
    print(f"budget={budget:6.1f}  z_opt range [{(yopt*h).min():.3f},{(yopt*h).max():.3f}]  objective: exact {f(yopt):.5f}  "
          f"Gt-fixed-pt {f(yt):.5f}  derivation(G frozen) {f(yd):.5f}  max rel |y-yopt|: Gt {np.max(np.abs(yt-yopt)/yopt):.3f} "
          f"G {np.max(np.abs(yd-yopt)/yopt):.3f}")

print("\n== D. whole-network cost ½G0 yᵀ(H∘C)y, H = diag + coherent rank-1 across sides; exact KKT vs per-side rules ==")
G0, mu = 1.0, 0.5
m, p = 3, 8
N = m * p
dg = np.exp(rng.uniform(np.log(0.2), np.log(5.0), N))
for amp in (0.5, 1.5, 3.0):
    v = np.exp(rng.uniform(np.log(0.3), np.log(1.0), N)) * amp   # coherent output direction, all sides
    H = np.diag(dg) + np.outer(v, v)
    C = 0.5 * H                                               # A6
    K = H * C
    nn, hh = np.diag(C), np.diag(H)
    s2 = 0.3 * nn
    b = NU * nn + s2
    y = np.linalg.solve(G0 * K + mu * np.diag(b), s2)          # exact stationary point at fixed μ
    chi_cost = 1 - (y ** 2 * np.diag(K)).sum() / (y @ K @ y)
    chi_row = 1 - y * np.diag(K) / (K @ y)
    f = lambda yy: yy @ s2 - 0.5 * G0 * yy @ K @ yy - 0.5 * mu * (yy ** 2 * b).sum()
    print(f"amp={amp}: all y>0 {bool((y > 0).all())}; cost-share χ={chi_cost:.3f}, row χ_j in [{chi_row.min():.3f},{chi_row.max():.3f}]")
    for name, kap in (("diag", hh * nn), ("global χ", hh * nn / (1 - chi_cost)), ("row χ_j", hh * nn / (1 - chi_row))):
        yy = s2 / (G0 * kap + mu * b)
        print(f"   {name:9s}: objective {f(yy):.5f} vs exact {f(y):.5f}; max rel |y-y*| {np.max(np.abs(yy - y) / np.abs(y)):.3f}")

print("\n== E. merged-Frobenius A–B cross term 2<B dA, dB A> under pure noise (identity metrics, same batch) ==")
d_out, d_in, r = 64, 48, 8
A = rng.normal(size=(r, d_in)) / np.sqrt(d_in)
B = rng.normal(size=(d_out, r)) / np.sqrt(r)
vals = []
for t in range(2000):
    Gd = rng.normal(size=(d_out, d_in))            # dense-gradient noise, shared by both factors
    gA, gB = B.T @ Gd, Gd @ A.T
    dA, dB = gA / np.linalg.norm(gA), gB / np.linalg.norm(gB)
    a2, b2 = np.linalg.norm(B @ dA) ** 2, np.linalg.norm(dB @ A) ** 2
    vals.append(2 * np.sum((B @ dA) * (dB @ A)) / (a2 + b2))
vals = np.array(vals)
print(f"cross / (‖BdA‖²+‖dBA‖²): mean {vals.mean():.3f} ± {vals.std() / np.sqrt(len(vals)):.3f} (always >0: {(vals > 0).mean():.3f})")
