"""Minimal toy: linear regression, LoRA with A frozen at random init, signSGD (no momentum) on B.

  x ~ N(0, Sigma_x) in R^d, Sigma_x = Qx diag(lam) Qx^T with lam_i ~ i^-xalpha (mean 1)
  y = W* x + noise_std * eps,   W* = W0 + D*,  D* = Q1 diag(s) Q2^T with s_i ~ i^-alpha, ||D*||_F = dnorm
  student W = W0 + B A,  A (r x d) fixed with N(0, 1/d) entries,  B (d x r) starts at 0
  batch loss 1/2 mean ||W x - y||^2;  population excess loss L(B) = 1/2 tr((B A - D*) Sigma_x (B A - D*)^T)
  update B <- B - eta sign(G_B)
Logs the population excess loss at the eval steps for every lr and S = run-mean ||dB A||_F, and S*, eta* per rank
(vertex of a quadratic in log S / log eta through the 3 grid points around the lowest final loss).
The quadratic is exact here, so the effective-SGD analysis of signSGD can be checked without a basin approximation."""
import argparse, json, math
import numpy as np
import torch


def vertex(x, y, i):
    if not 0 < i < len(x) - 1:
        return x[i], True
    c = np.polyfit(np.log(x[i - 1:i + 2]), y[i - 1:i + 2], 2)
    return (float(np.exp(-c[1] / (2 * c[0]))) if c[0] > 0 else x[i]), False


def run(rank, lrs, a, dev):
    g = torch.Generator(device=dev).manual_seed(a.seed)
    d, L = a.d, len(lrs)
    rn = lambda *s: torch.randn(*s, generator=g, device=dev)
    s = torch.arange(1, d + 1, device=dev, dtype=torch.float32) ** (-a.alpha); s = a.dnorm * s / s.norm()
    Q1, _ = torch.linalg.qr(rn(d, d)); Q2, _ = torch.linalg.qr(rn(d, d))
    Dst = (Q1 * s) @ Q2.T
    lam = torch.arange(1, d + 1, device=dev, dtype=torch.float32) ** (-a.xalpha); lam = lam / lam.mean()
    Qx, _ = torch.linalg.qr(rn(d, d))
    Lx = Qx * lam.sqrt()                                     # x = Lx z
    Sig = (Qx * lam) @ Qx.T
    A = rn(rank, d) / math.sqrt(d)
    eta = torch.tensor(lrs, device=dev, dtype=torch.float32).view(L, 1, 1)
    B = torch.zeros(L, d, rank, device=dev)
    def pop(B):                                              # 1/2 tr(E Sig E^T), E = B A - D*
        E = B @ A - Dst
        return 0.5 * ((E @ Sig) * E).sum((1, 2))
    S_sum, evals, out = torch.zeros(L, device=dev), set(a.evals), {}
    for t in range(1, a.steps + 1):
        X = Lx @ rn(d, a.batch)
        R = (B @ A - Dst) @ X - a.noise_std * rn(d, a.batch)        # residual (W0 cancels: student - teacher)
        GB = (R @ (A @ X).T) / a.batch
        dB = -eta * torch.sign(GB)
        S_sum += torch.linalg.matrix_norm(dB @ A)
        B = B + dB
        if t in evals:
            out[t] = {"loss": pop(B).tolist(), "Sbar": (S_sum / t).tolist()}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--d", type=int, default=1024); p.add_argument("--ranks", default="4,16,64,256")
    p.add_argument("--lr_min", type=float, default=1e-6); p.add_argument("--lr_max", type=float, default=1e-2)
    p.add_argument("--n_lr", type=int, default=25); p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--evals", default="300,1000,3000"); p.add_argument("--batch", type=int, default=64)
    p.add_argument("--alpha", type=float, default=0.5); p.add_argument("--xalpha", type=float, default=1.0)
    p.add_argument("--dnorm", type=float, default=4.0); p.add_argument("--noise_std", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--device", default="cuda"); p.add_argument("--out", default=None)
    a = p.parse_args(); a.evals = [int(x) for x in a.evals.split(",")]
    lrs = list(np.exp(np.linspace(np.log(a.lr_min), np.log(a.lr_max), a.n_lr)))
    res = {}
    for r in [int(x) for x in a.ranks.split(",")]:
        res[r] = run(r, lrs, a, a.device)
        for T, v in res[r].items():
            Lv, Sv = np.array(v["loss"]), np.array(v["Sbar"]); ok = np.isfinite(Lv); i = int(np.nanargmin(np.where(ok, Lv, np.inf)))
            S_star, e1 = vertex(Sv, Lv, i); eta_star, e2 = vertex(np.array(lrs), Lv, i)
            v.update({"S_star": S_star, "eta_star": eta_star, "edge": bool(e1 or e2), "Lmin": float(Lv[i])})
        last = res[r][a.steps]
        print(f"r{r}: S*={last['S_star']:.4g} eta*={last['eta_star']:.3g} Lmin={last['Lmin']:.4f}{' EDGE' if last['edge'] else ''}", flush=True)
    if a.out:
        json.dump({"args": vars(a), "lrs": lrs, "res": {str(r): {str(T): v for T, v in d.items()} for r, d in res.items()}}, open(a.out, "w"))


if __name__ == "__main__":
    main()
