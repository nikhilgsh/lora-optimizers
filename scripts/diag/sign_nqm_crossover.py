"""Batch-size crossover for sign methods with a fixed per-coordinate step scale on the
two-coordinate noisy quadratic of arXiv 2610.08975 (Section 5, Appendix C.1).

Model (paper eq. 5, 28-30): f(θ) = ½ Σ_i h_i θ_i², minibatch gradient g_i = h_i θ_i + sqrt(c_i/B) ζ_i,
ζ ~ N(0,1) fresh every step, θ_0,i ~ N(0, ρ_i²), budget T samples, S = T/B updates.

Optimizers (all with m_0 = 0, no weight decay):
  lin  : m ← μ m + (1-μ) g ;  θ ← θ - η a ⊙ m          (a = 1: SGD-M, a = 1/h: Newton-M)
  sign : m ← μ m + (1-μ) g ;  θ ← θ - η a ⊙ sign(m)    (a = 1: SignSGD-M; a ≠ 1: post-sign scale)
Each optimizer is tuned over η (and μ if --mus is given) at every B; the reported tuned risk is the
minimum over the grid of the Monte Carlo mean terminal loss (shared draws across optimizers and grid
points at one B).

Also reported:
  * the per-coordinate tuned step s_i*(B): argmin over the η grid of coordinate i's own loss under
    SignSGD with a = 1 (each coordinate's loss is separable, so this is the oracle per-coordinate step),
    and their ratio r*(B) = s_f*/s_s*;
  * at B = T, the exact one-step risk of a sign method with scale a (closed form, see the doc):
        R(a) = ½ Σ h ρ² - (Σ h a m)² / (2 Σ h a²),  m_i = κ h_i ρ_i² / sqrt(h_i² ρ_i² + c_i/T),  κ = sqrt(2/π).

Usage:
  python scripts/diag/sign_nqm_crossover.py --construction paper --T 1024
  python scripts/diag/sign_nqm_crossover.py --construction equal_loss --h 0.01 --c 0.32 --T 1024
  python scripts/diag/sign_nqm_crossover.py --construction equal_loss --h 0.01 --c 0.32 --T 1024 --mus 0,0.5,0.9
"""
import argparse
import json
import math
import time

import torch

KAPPA = math.sqrt(2.0 / math.pi)


def simulate(h, c, rho, T, methods, lrs, mus, N, seed):
    """Tuned terminal risk per method and batch. methods: list of (name, kind, scale vector)."""
    h, c, rho = (torch.tensor(v, dtype=torch.float32) for v in (h, c, rho))
    d = h.numel()
    M, U, L = len(methods), len(mus), len(lrs)
    scale = torch.stack([torch.tensor(a, dtype=torch.float32) for _, _, a in methods]).view(M, 1, 1, 1, d)
    is_sign = torch.tensor([k == "sign" for _, k, _ in methods]).view(M, 1, 1, 1, 1)
    lr = torch.tensor(lrs, dtype=torch.float32).view(1, 1, L, 1, 1)
    mu = torch.tensor(mus, dtype=torch.float32).view(1, U, 1, 1, 1)
    out = {}
    for j in range(int(math.log2(T)) + 1):
        B = 2 ** j
        S = T // B
        gen = torch.Generator().manual_seed(seed * 100003 + B)
        th = (torch.randn(N, d, generator=gen) * rho).expand(M, U, L, N, d).clone()
        m = torch.zeros_like(th)
        sd = torch.sqrt(c / B)
        for _ in range(S):
            g = h * th + sd * torch.randn(N, d, generator=gen)
            m = mu * m + (1 - mu) * g
            th = th - lr * scale * torch.where(is_sign, torch.sign(m), m)
        per = torch.nan_to_num(0.5 * h * th ** 2, nan=float("inf"), posinf=float("inf")).mean(-2)  # M,U,L,d
        tot = per.sum(-1)
        rows = {}
        for i, (name, _, _) in enumerate(methods):
            flat = tot[i].reshape(-1)
            k = int(torch.argmin(flat))
            rows[name] = {"risk": flat[k].item(), "lr": lrs[k % L], "mu": mus[k // L]}
        # oracle per-coordinate steps from the a = 1 sign method at mu = mus[0]
        i1 = [n for n, _, _ in methods].index("sign a_f=1")
        coord = per[i1, 0]  # L,d
        s_star = [lrs[int(torch.argmin(coord[:, q]))] for q in range(d)]
        f_star = [coord[:, q].min().item() for q in range(d)]
        out[B] = {"methods": rows, "s_star": s_star, "coord_risk": f_star}
    return out


def exact_one_step(h, c, rho, T, a):
    """Exact B = T risk of a sign method with post-sign scale a, tuned over eta (m_0 = 0)."""
    m = [KAPPA * hi * ri ** 2 / math.sqrt(hi ** 2 * ri ** 2 + ci / T) for hi, ci, ri in zip(h, c, rho)]
    base = 0.5 * sum(hi * ri ** 2 for hi, ri in zip(h, rho))
    num = sum(hi * ai * mi for hi, ai, mi in zip(h, a, m))
    den = sum(hi * ai ** 2 for hi, ai in zip(h, a))
    return base - num ** 2 / (2 * den)


def predict_flat(h, c, rho, T, B):
    """Noise-dominated (linearised-sign) prediction for one noisy coordinate under SignSGD, mu = 0.

    With x = s kappa h sqrt(B/c) and u = x T/B, the coordinate risk is
        F(u) = 1/2 h rho^2 e^{-2u} + (pi c / (8 h T)) u (1 - e^{-2u}),
    independent of B; s* = u* sqrt(c B) / (kappa h T).
    """
    us = [10 ** (-3 + 0.001 * k) for k in range(5001)]
    F = [0.5 * h * rho ** 2 * math.exp(-2 * u) + math.pi * c / (8 * h * T) * u * (1 - math.exp(-2 * u)) for u in us]
    k = min(range(len(us)), key=F.__getitem__)
    u = us[k]
    return {"u_star": u, "s_star": u * math.sqrt(c * B) / (KAPPA * h * T), "risk": F[k]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--construction", choices=["paper", "equal_loss"], default="paper")
    p.add_argument("--T", type=int, default=1024)
    p.add_argument("--h", type=float, default=0.01, help="flat curvature (equal_loss)")
    p.add_argument("--c", type=float, default=0.32, help="flat single-example noise variance (equal_loss)")
    p.add_argument("--N", type=int, default=4096)
    p.add_argument("--mus", type=str, default="0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    T = args.T
    if args.construction == "paper":
        # Appendix C.1.2: H = diag(1/(T+1), 1), Sigma = diag(1/(4T), 0), theta_0 ~ N(0, I)
        h, c, rho = [1.0 / (T + 1), 1.0], [1.0 / (4 * T), 0.0], [1.0, 1.0]
        ratios = [1, 2, 4, 8, 16, math.sqrt(T + 1)]
    else:
        # equal initial loss per coordinate: h_i rho_i^2 = 1
        h, c, rho = [args.h, 1.0], [args.c, 0.0], [args.h ** -0.5, 1.0]
        R = args.h ** -0.5
        ratios = [1, R / 4, R / 2, R, 2 * R, 4 * R, 1 / args.h]
    methods = [("SGD", "lin", [1.0, 1.0]), ("Newton", "lin", [1.0 / h[0], 1.0 / h[1]])]
    methods += [(f"sign a_f={r:g}", "sign", [float(r), 1.0]) for r in ratios]
    lrs = [10 ** (-7 + 0.125 * k) for k in range(73)]  # 1e-7 .. 1e2
    mus = [float(x) for x in args.mus.split(",")]
    t0 = time.time()
    res = simulate(h, c, rho, T, methods, lrs, mus, args.N, args.seed)
    elapsed = time.time() - t0
    names = [n for n, _, _ in methods]
    print(f"construction={args.construction} T={T} h={h} c={c} rho={rho} N={args.N} mus={mus}  ({elapsed:.1f}s)")
    print("B      " + " ".join(f"{n:>14s}" for n in names) + "   r*=s_f*/s_s*  best sign scale")
    for B, r in res.items():
        sign_names = [n for n in names if n.startswith("sign")]
        best = min(sign_names, key=lambda n: r["methods"][n]["risk"])
        ratio = r["s_star"][0] / r["s_star"][1]
        print(f"{B:<6d} " + " ".join(f"{r['methods'][n]['risk']:14.4g}" for n in names)
              + f"   {ratio:10.3g}   {best}")
    print("\nflat coordinate (index 0) under SignSGD a=1, mu=mus[0]: measured vs noise-dominated prediction")
    print("B      SNR_f0(B)   s_f* meas   s_f* pred   flat risk meas   flat risk pred   s_s* meas")
    for B, r in res.items():
        pr = predict_flat(h[0], c[0], rho[0], T, B)
        snr = B * h[0] ** 2 * rho[0] ** 2 / c[0]
        print(f"{B:<6d} {snr:10.3g}  {r['s_star'][0]:10.3g}  {pr['s_star']:10.3g}  "
              f"{r['coord_risk'][0]:15.4g}  {pr['risk']:15.4g}  {r['s_star'][1]:10.3g}")
    print("\nexact one-step (B = T) risk vs simulated:")
    for n, _, a in methods:
        if n.startswith("sign"):
            print(f"  {n:>14s}  exact {exact_one_step(h, c, rho, T, a):.4g}   sim {res[T]['methods'][n]['risk']:.4g}")
    if args.out:
        json.dump({"args": vars(args), "h": h, "c": c, "rho": rho, "methods": names,
                   "results": {str(k): v for k, v in res.items()}}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
