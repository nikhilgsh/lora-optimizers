"""One-step probes on the toy trajectory (scripts/toy/toy.py shared) at a fixed lr per rank.

Same teacher, data and optimizers as lora_playground.toy.shared (same seed -> same trajectory as the lr-grid run at that lr).
At each probe step T, from the current state (factors + optimizer moments), K fresh minibatches each give one candidate
merged step U_k = B dA_k + dB_k A (not applied); then
    noise fraction  nf    = N^2 / mean||U_k||_F^2,   N^2 = mean_k ||U_k - U_mean||_F^2 * K/(K-1)
    N/signal              = N / sqrt(max(||U_mean||^2 - N^2/K, 0))
    alignment       al    = <-G_pop, U_mean> / (||G_pop||_F ||U_mean||_F),   G_pop = (W - W*) Sigma_x  (population W-gradient)
    floor           F     = L(W_T) - L(W_bar_T),   W_bar = bias-corrected EMA of the merged weight W = B A (beta_ema)
    c                     = E||U_noise||_F^2 / (4 F lr)   with E||U_noise||^2 = N^2
"""
import argparse
import json
import math

import torch

from lora_playground.toy.linalg import polar_svd as polar


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--d", type=int, default=1024)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--opt", choices=["sgd", "polar", "polora", "adam"], required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--probes", type=str, default="1000,3000")
    p.add_argument("--draws", type=int, default=16)
    p.add_argument("--beta_ema", type=float, default=0.995)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--xalpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--swap_factor", type=float, default=1.0, help="run at lr*swap_factor for steps <= swap_at")
    p.add_argument("--swap_at", type=int, default=0)
    args = p.parse_args()
    DEV = args.device
    DT = torch.float32 if DEV != "cpu" else torch.float64
    probes = {int(x) for x in args.probes.split(",")}
    g = torch.Generator(device=DEV).manual_seed(args.seed)
    d, r = args.d, args.rank
    Q1, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=DT, device=DEV))
    Q2, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=DT, device=DEV))
    s = torch.arange(1, d + 1, dtype=DT, device=DEV) ** (-args.alpha)
    s = s / s.norm()
    Wst = Q1 @ torch.diag(s) @ Q2.T
    lam = torch.arange(1, d + 1, dtype=DT, device=DEV) ** (-args.xalpha)
    lam = lam / lam.mean()
    Qx, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=DT, device=DEV))
    Sx = Qx @ torch.diag(lam) @ Qx.T
    Lx = Qx @ torch.diag(lam.sqrt())
    lr = args.lr * args.swap_factor if args.swap_at > 0 else args.lr
    S_hist = []
    # leading batch dim 1 so the RNG stream matches the grid run's per-lr slice only when L=1 (n_lr=1)
    A = (torch.randn(r, d, generator=g, dtype=DT, device=DEV) / math.sqrt(d)).unsqueeze(0)
    B = torch.zeros(1, d, r, dtype=DT, device=DEV)
    st = {"mA": torch.zeros_like(A), "mB": torch.zeros_like(B), "vA": torch.zeros_like(A), "vB": torch.zeros_like(B)}

    def update(A, B, st, X, E, t):
        R = (B @ A - Wst) @ X - E
        G = R @ X.T / args.batch
        GA, GB = B.transpose(1, 2) @ G, G @ A.transpose(1, 2)
        n = dict(st)
        if args.opt in ("sgd", "polar", "polora"):
            n["mA"] = args.beta * st["mA"] + GA
            n["mB"] = args.beta * st["mB"] + GB
            if args.opt == "sgd":
                dA, dB = -lr * n["mA"], -lr * n["mB"]
            elif args.opt == "polar":
                dA, dB = -lr * polar(n["mA"]), -lr * polar(n["mB"])
            else:
                rho = lr / (torch.linalg.matrix_norm(A, ord=2) + torch.linalg.matrix_norm(B, ord=2)).view(-1, 1, 1)
                dA, dB = -rho * polar(n["mA"]), -rho * polar(n["mB"])
        else:
            b1, b2 = 0.9, 0.999
            n["mA"] = b1 * st["mA"] + (1 - b1) * GA
            n["mB"] = b1 * st["mB"] + (1 - b1) * GB
            n["vA"] = b2 * st["vA"] + (1 - b2) * GA ** 2
            n["vB"] = b2 * st["vB"] + (1 - b2) * GB ** 2
            c1, c2 = 1 - b1 ** t, 1 - b2 ** t
            dA = -lr * (n["mA"] / c1) / ((n["vA"] / c2).sqrt() + 1e-8)
            dB = -lr * (n["mB"] / c1) / ((n["vB"] / c2).sqrt() + 1e-8)
        return dA, dB, n

    def pop_loss(W):
        D = W - Wst
        return 0.5 * torch.einsum("ij,jk,ik->", D, Sx, D).item()

    Wbar = torch.zeros(d, d, dtype=DT, device=DEV)
    gp = torch.Generator(device=DEV).manual_seed(args.seed + 12345)    # probe draws use their own stream
    out = []
    for t in range(1, args.steps + 1):
        X = Lx @ torch.randn(d, args.batch, generator=g, dtype=DT, device=DEV)
        E = args.noise * torch.randn(1, d, args.batch, generator=g, dtype=DT, device=DEV)
        if t in probes:
            Us, dAs, dBs = [], [], []
            for _ in range(args.draws):
                Xk = Lx @ torch.randn(d, args.batch, generator=gp, dtype=DT, device=DEV)
                Ek = args.noise * torch.randn(1, d, args.batch, generator=gp, dtype=DT, device=DEV)
                dA, dB, _ = update(A, B, st, Xk, Ek, t)
                Us.append((B @ dA + dB @ A)[0])
                dAs.append(dA)
                dBs.append(dB)
            Us = torch.stack(Us)
            Um = Us.mean(0)
            K = args.draws
            N2 = (Us - Um).square().sum((1, 2)).mean().item() * K / (K - 1)
            sig2 = max(Um.square().sum().item() - N2 / K, 0.0)
            mean_sq = Us.square().sum((1, 2)).mean().item()
            W = (B @ A)[0]
            Gp = (W - Wst) @ Sx
            al = -(Gp * Um).sum().item() / (Gp.norm().item() * Um.norm().item())
            corr = 1 - args.beta_ema ** (t - 1)
            F = pop_loss(W) - pop_loss(Wbar / corr) if t > 1 else float("nan")
            # curvature along the actual step (loss is exactly quadratic here, so 2b/S^2 = <U, U Sigma_x>/||U||^2)
            kappa = (torch.einsum("kij,jl,kil->k", Us, Sx, Us) / Us.square().sum((1, 2))).mean().item()
            # exact one-step loss change along each draw: a = <G_pop, U>, b = 1/2 <U, U Sigma_x>; t* = -a/(2b)
            a_k = torch.einsum("ij,kij->k", (B @ A)[0].sub(Wst) @ Sx, Us)
            b_k = 0.5 * torch.einsum("kij,jl,kil->k", Us, Sx, Us)
            a1, b1 = a_k.mean().item(), b_k.mean().item()
            # same quantities along the FACTOR path (A0 + t dA, B0 + t dB), as the real loss_delta probe does
            # (train.py: midpoint of the factors at t = 1/2): W(t) = BA + tU + t^2 dB dA, so b includes <G_W, dB dA>
            l0 = pop_loss((B @ A)[0])
            fa, fb = [], []
            for k in range(len(dAs)):
                f1 = pop_loss(((B + dBs[k]) @ (A + dAs[k]))[0]) - l0
                fh = pop_loss(((B + 0.5 * dBs[k]) @ (A + 0.5 * dAs[k]))[0]) - l0
                fa.append(4 * fh - f1)
                fb.append(2 * (f1 - 2 * fh))
            af, bf = sum(fa) / len(fa), sum(fb) / len(fb)
            # population factor gradients: ||G||_1 / (sqrt(N) ||G||_F) over [G_A, G_B], and their Frobenius norm
            Gw = ((B @ A)[0] - Wst) @ Sx
            Gf = torch.cat([(B[0].T @ Gw).flatten(), (Gw @ A[0].T).flatten()])
            l1_ratio = (Gf.abs().sum() / (math.sqrt(Gf.numel()) * Gf.norm())).item()
            gfac_F = Gf.norm().item()
            n1 = args.swap_at if args.swap_at else len(S_hist)
            rec = {"step": t, "rank": r, "lr": lr, "opt": args.opt, "swap_factor": args.swap_factor,
                   "swap_at": args.swap_at, "S_phase1": sum(S_hist[:n1]) / max(len(S_hist[:n1]), 1), "S": math.sqrt(mean_sq), "noise_frac": N2 / mean_sq,
                   "kappa_u": kappa, "a": a1, "b": b1, "t_star": -a1 / (2 * b1) if b1 > 0 else float("nan"),
                   "a_over_S": a1 / math.sqrt(mean_sq), "b_over_S2": b1 / mean_sq,
                   "a_fac": af, "b_fac": bf, "t_star_fac": -af / (2 * bf) if bf > 0 else float("nan"),
                   "kappa_fac": 2 * bf / mean_sq,
                   "g_S_over_lr": math.sqrt(mean_sq) / lr, "l1_ratio": l1_ratio, "Gfac_F": gfac_F,
                   "N_over_signal": math.sqrt(N2 / sig2) if sig2 > 0 else float("inf"), "align": al,
                   "loss": pop_loss(W), "F_ema": F, "c": N2 / (4 * F * lr) if F > 0 else float("nan")}
            print(json.dumps(rec), flush=True)
            out.append(rec)
        if args.swap_at and t == args.swap_at + 1:
            lr = args.lr
        dA, dB, st = update(A, B, st, X, E, t)
        S_hist.append(torch.linalg.matrix_norm((B @ dA + dB @ A)[0]).item())
        A, B = A + dA, B + dB
        Wbar = args.beta_ema * Wbar + (1 - args.beta_ema) * (B @ A)[0]


if __name__ == "__main__":
    main()
