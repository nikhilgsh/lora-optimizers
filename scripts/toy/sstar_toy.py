"""Toy model of S̄* sharing across LoRA rank (CPU).

Teacher y = W* x + ε, x ~ N(0, Σ_x) with power-law spectrum; student W = W0 + B A, A (r×d) frozen at a random init
(as at r256, where ~99% of the merged step is dB·A), B (d×r) zero-init. Step: dB = -ρ polar(G_B), G_B = G Aᵀ the
minibatch factor gradient, ρ = η / (σmax(A) + σmax(B)) (PoLoRA's factor-step size). Population loss
L(W) = ½ tr((W - W*) Σ_x (W - W*)ᵀ) is exact. S̄ = run-mean ||dB A||_F. Weight EMA of B gives L(w̄); noise = L(W) - L(w̄).
Usage: python scripts/toy/sstar_toy.py [--d 256] [--ranks 16 128] [--T 4000]"""
import argparse, json, math
import torch

p = argparse.ArgumentParser()
p.add_argument("--d", type=int, default=256); p.add_argument("--ranks", type=int, nargs="+", default=[16, 128])
p.add_argument("--T", type=int, default=4000); p.add_argument("--m", type=int, default=16)
p.add_argument("--noise", type=float, default=1.0); p.add_argument("--alpha_x", type=float, default=1.0)
p.add_argument("--alpha_w", type=float, default=0.5); p.add_argument("--etas", type=float, nargs="+",
               default=[2 ** k * 1e-3 for k in range(-2, 7)])
p.add_argument("--ema", type=float, default=0.99); p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="results/toy/sstar_toy.json")
a = p.parse_args()
torch.manual_seed(a.seed); d = a.d
lam = torch.arange(1, d + 1, dtype=torch.float64) ** -a.alpha_x; lam = lam / lam.sum() * d          # Σ_x eigenvalues
U = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))[0]; Sx_half = U * lam.sqrt()             # x = Sx_half z
Wt = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))[0] @ torch.diag(torch.arange(1, d + 1, dtype=torch.float64) ** -a.alpha_w) @ torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))[0].T
Wt = Wt / Wt.norm() * math.sqrt(d) ** 0.5                                                            # task displacement W* - W0
Sx = Sx_half @ Sx_half.T
loss = lambda D: 0.5 * torch.trace(D @ Sx @ D.T).item()                                              # D = W - W*
CKPT = sorted({250, 500, 1000, 2000, a.T} | {t for t in (a.T // 4, a.T // 2) if t})


def smax(M):
    return torch.linalg.matrix_norm(M, ord=2).item()


out = {"args": vars(a), "runs": []}
for r in a.ranks:
    g = torch.Generator().manual_seed(1000 + r)
    A = (torch.rand(r, d, generator=g, dtype=torch.float64) * 2 - 1) / math.sqrt(d)                  # kaiming_uniform(a=√5)
    sA = smax(A)
    for eta in a.etas:
        gd = torch.Generator().manual_seed(7)                                                         # same data stream per run
        B = torch.zeros(d, r, dtype=torch.float64); Bema = B.clone(); S_sum = 0.0; rec = {}
        for t in range(1, a.T + 1):
            z = torch.randn(d, a.m, generator=gd, dtype=torch.float64); x = Sx_half @ z
            eps = a.noise * torch.randn(d, a.m, generator=gd, dtype=torch.float64)
            Dm = B @ A - Wt                                                                           # W - W*
            G = (Dm @ x - eps) @ x.T / a.m                                                            # dL/dW on the minibatch
            GB = G @ A.T
            Uu, sv, Vh = torch.linalg.svd(GB, full_matrices=False)
            keep = sv > 1e-6 * sv[0]; Uu, Vh = Uu[:, keep], Vh[keep]                                  # polar on the gradient's support only
            rho = eta / (sA + smax(B))
            dB = -rho * (Uu @ Vh)
            S_sum += (dB @ A).norm().item(); B = B + dB
            Bema = a.ema * Bema + (1 - a.ema) * B
            if t in CKPT:
                rec[t] = {"L": loss(B @ A - Wt), "L_ema": loss(Bema / (1 - a.ema ** t) @ A - Wt), "Sbar": S_sum / t,
                          "BA": (B @ A).norm().item()}
        floor = loss(Wt @ Sx @ A.T @ torch.linalg.solve(A @ Sx @ A.T, A) - Wt)                        # best W in row(A)
        out["runs"].append({"r": r, "eta": eta, "floor": floor, "rec": rec})
        print(f"r={r:<4} eta={eta:<9.4g} floor={floor:.4f} " + " ".join(f"T{t}:L={v['L']:.4f}/ema {v['L_ema']:.4f} S={v['Sbar']:.4f}" for t, v in rec.items() if t in (500, 2000, a.T)), flush=True)
import os; os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
