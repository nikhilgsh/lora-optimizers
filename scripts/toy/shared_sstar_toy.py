"""Toy model for the shared optimal step size S̄* across LoRA rank (docs/notes/shared_step_size.md).

One linear layer, teacher-student least squares, LoRA adapter Delta = B A (A: r x d, B: d x r, B0 = 0, PEFT init):
    y = W* x + label_noise,   x ~ N(0, Sigma_x),   loss(Delta) = 1/2 E||(Delta - W*) x||^2   (population, closed form)
W* has singular values s_k = k^(-alpha) (full rank), so higher rank reaches lower loss, as in the real runs.
Minibatch gradient G = (Delta - W*) X Xᵀ/b - E Xᵀ/b at batch b, factor gradients G_A = Bᵀ G, G_B = G Aᵀ.

Optimizers (all run batched over a log grid of lr):
    sgd   : momentum m <- beta m + G_factor, step = -lr * m
    polar : momentum m <- beta m + G_factor, step = -lr * polar(m) per factor            (Product-Muon / Dimuon-like)
    polora: momentum, polar(m) per factor scaled to sigma_max = rho = lr / (sigma_max(A) + sigma_max(B)) (the PoLoRA
            step-size rule, optim.CurvatureWhitenLoRA; its diagonal/Kronecker whitening is omitted), so ||U||_2 <= lr
    adam  : Adam on A and B (bias-corrected, eps 1e-8)
S(t) = ||B0 dA + dB A0||_F per step (first-order merged step, same definition as the real runs).
S̄*(T): per rank, argmin over the lr grid of loss(T), refined by a quadratic in log S̄(0..T) through the 3 best points.
"""
import argparse
import json
import math

import torch

DT = torch.float64
DEV = "cpu"


def polar(M):
    """U Vᵀ on the nonzero singular directions (a zero matrix maps to zero, as Newton-Schulz does)."""
    U, sv, Vh = torch.linalg.svd(M, full_matrices=False)
    keep = (sv > 1e-6 * sv.amax(-1, keepdim=True).clamp_min(1e-30)).to(M.dtype)
    return (U * keep.unsqueeze(-2)) @ Vh


def run(rank, lrs, args, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    d = args.d
    # teacher: random orthogonal frames, power-law spectrum
    Q1, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=DT, device=DEV))
    Q2, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=DT, device=DEV))
    s = torch.arange(1, d + 1, dtype=DT, device=DEV) ** (-args.alpha)
    s = s / s.norm()                                                                     # ||W*||_F = 1 for every alpha
    Wst = Q1 @ torch.diag(s) @ Q2.T
    lam = torch.arange(1, d + 1, dtype=DT, device=DEV) ** (-args.xalpha)
    lam = lam / lam.mean()
    Qx, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=DT, device=DEV))
    Sx = Qx @ torch.diag(lam) @ Qx.T
    Lx = Qx @ torch.diag(lam.sqrt())
    L = len(lrs)
    lr = torch.tensor(lrs, dtype=DT, device=DEV).view(L, 1, 1)
    A = (torch.randn(rank, d, generator=g, dtype=DT, device=DEV) / math.sqrt(d)).expand(L, rank, d).clone()
    B = torch.zeros(L, d, rank, dtype=DT, device=DEV)
    mA, mB = torch.zeros_like(A), torch.zeros_like(B)
    vA, vB = torch.zeros_like(A), torch.zeros_like(B)
    S_hist, loss_at, gn = [], {}, []
    evals = set(args.evals)

    def pop_loss(A, B):
        D = B @ A - Wst
        return 0.5 * torch.einsum("lij,jk,lik->l", D, Sx, D)

    for t in range(1, args.steps + 1):
        X = Lx @ torch.randn(d, args.batch, generator=g, dtype=DT, device=DEV)          # d x b, shared across lrs
        E = args.noise * torch.randn(L, d, args.batch, generator=g, dtype=DT, device=DEV)
        R = (B @ A - Wst) @ X - E                                                        # residual, L x d x b
        G = R @ X.T / args.batch
        GA, GB = B.transpose(1, 2) @ G, G @ A.transpose(1, 2)
        if t % 25 == 0:                                                                  # gradient noise/signal in the B-factor gradient
            GBp = ((B @ A - Wst) @ Sx) @ A.transpose(1, 2)
            gn.append((t, ((GB - GBp).flatten(1).norm(dim=1) / GBp.flatten(1).norm(dim=1).clamp_min(1e-30)).clone()))
        if args.opt == "sgd":
            mA = args.beta * mA + GA
            mB = args.beta * mB + GB
            dA, dB = -lr * mA, -lr * mB
        elif args.opt == "polora":
            mA = args.beta * mA + GA
            mB = args.beta * mB + GB
            rho = lr / (torch.linalg.matrix_norm(A, ord=2) + torch.linalg.matrix_norm(B, ord=2)).view(L, 1, 1)
            dA, dB = -rho * polar(mA), -rho * polar(mB)
        elif args.opt == "polar":
            mA = args.beta * mA + GA
            mB = args.beta * mB + GB
            dA, dB = -lr * polar(mA), -lr * polar(mB)
        elif args.opt == "polora_w":
            # PoLoRA whitening (same as shared_sstar_nl.py polora_w): r x r factor on the small side, diagonal on the
            # large side, whiten -> polar -> unwhiten, each factor step rescaled to sigma_max = rho
            from shared_sstar_nl import inv_sqrt_rel, diag_inv_sqrt_rel
            if t == 1:
                CB = torch.zeros(L, rank, rank, dtype=DT, device=DEV); CA = torch.zeros_like(CB)
                Qd = torch.zeros(L, d, dtype=DT, device=DEV); Pd = torch.zeros_like(Qd)
            mA = args.beta * mA + GA
            mB = args.beta * mB + GB
            CB = 0.99 * CB + 0.01 * GA @ GA.transpose(1, 2)
            CA = 0.99 * CA + 0.01 * GB.transpose(1, 2) @ GB
            Qd = 0.99 * Qd + 0.01 * GA.square().sum(1)
            Pd = 0.99 * Pd + 0.01 * GB.square().sum(2)
            CBi, CAi = inv_sqrt_rel(CB), inv_sqrt_rel(CA)
            qi, pi = diag_inv_sqrt_rel(Qd).unsqueeze(1), diag_inv_sqrt_rel(Pd).unsqueeze(2)
            rA = CBi @ polar(CBi @ mA * qi) * qi
            rB = pi * polar(pi * mB @ CAi) @ CAi
            rho = lr / (torch.linalg.matrix_norm(A, ord=2) + torch.linalg.matrix_norm(B, ord=2)).view(L, 1, 1)
            dA = -rho * rA / torch.linalg.matrix_norm(rA, ord=2).clamp_min(1e-30).view(L, 1, 1)
            dB = -rho * rB / torch.linalg.matrix_norm(rB, ord=2).clamp_min(1e-30).view(L, 1, 1)
        else:
            b1, b2 = 0.9, 0.999
            mA = b1 * mA + (1 - b1) * GA; mB = b1 * mB + (1 - b1) * GB
            vA = b2 * vA + (1 - b2) * GA ** 2; vB = b2 * vB + (1 - b2) * GB ** 2
            c1, c2 = 1 - b1 ** t, 1 - b2 ** t
            dA = -lr * (mA / c1) / ((vA / c2).sqrt() + 1e-8)
            dB = -lr * (mB / c1) / ((vB / c2).sqrt() + 1e-8)
        U = B @ dA + dB @ A
        S_hist.append(torch.linalg.matrix_norm(U).clone())
        A = A + dA
        B = B + dB
        if t in evals:
            loss_at[t] = pop_loss(A, B).clone()
    S = torch.stack(S_hist)                                                              # steps x L
    nsr = lambda T: torch.stack([v for t_, v in gn if T / 2 < t_ <= T]).mean(0).tolist()
    return {T: {"loss": loss_at[T].tolist(), "Sbar": S[:T].mean(0).tolist(), "gnoise": nsr(T)} for T in loss_at}


def sstar(lrs, rec):
    loss, Sb = rec["loss"], rec["Sbar"]
    ok = [i for i in range(len(lrs)) if math.isfinite(loss[i])]
    i = min(ok, key=lambda j: loss[j])
    if i in (ok[0], ok[-1]):
        return None, lrs[i], "edge"
    import numpy as np
    y = [loss[j] for j in (i - 1, i, i + 1)]
    out = []
    for xs in ([math.log(Sb[j]) for j in (i - 1, i, i + 1)], [math.log(lrs[j]) for j in (i - 1, i, i + 1)]):
        a, b, _ = np.polyfit(xs, y, 2)
        out.append(math.exp(-b / (2 * a)) if a > 0 else math.exp(xs[1]))
    return out[0], out[1], "ok"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--ranks", type=str, default="2,4,8,16,32")
    p.add_argument("--opt", choices=["sgd", "polar", "polora", "polora_w", "adam"], default="polar")
    p.add_argument("--lr_min", type=float, default=1e-3)
    p.add_argument("--lr_max", type=float, default=0.3)
    p.add_argument("--n_lr", type=int, default=16)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--evals", type=str, default="300,1000,3000")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--alpha", type=float, default=1.0, help="teacher spectrum exponent")
    p.add_argument("--xalpha", type=float, default=1.0, help="input covariance spectrum exponent")
    p.add_argument("--beta", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()
    args.evals = [int(x) for x in args.evals.split(",")]
    lrs = [args.lr_min * (args.lr_max / args.lr_min) ** (i / (args.n_lr - 1)) for i in range(args.n_lr)]
    torch.set_num_threads(8)
    global DT, DEV
    DEV = args.device
    DT = torch.float32 if DEV != "cpu" else torch.float64
    res = {}
    for r in [int(x) for x in args.ranks.split(",")]:
        res[r] = run(r, lrs, args, args.seed)
    print(f"opt={args.opt} d={args.d} alpha={args.alpha} xalpha={args.xalpha} batch={args.batch} noise={args.noise}")
    for T in args.evals:
        row = {}
        for r in res:
            s, l, st = sstar(lrs, res[r][T])
            row[r] = (s, l, st, min(x for x in res[r][T]["loss"] if math.isfinite(x)))
        print(f"T={T}: " + "  ".join(f"r{r}: S*={v[0]:.4g} eta*={v[1]:.3g} S*/eta*={v[0] / v[1]:.3g} Lmin={v[3]:.4g}" if v[0] else f"r{r}: edge lr={v[1]:.3g}" for r, v in row.items()))
    if args.out:
        json.dump({"args": vars(args), "lrs": lrs, "res": {str(r): {str(T): v for T, v in d.items()} for r, d in res.items()}},
                  open(args.out, "w"))


if __name__ == "__main__":
    main()
