"""Nonlinear toy for the shared optimal step size S̄* across LoRA rank: LoRA on the first layer of a 2-layer tanh net.

    student  y = V tanh((W0 + B A) x)       teacher  y* = V tanh((W0 + Delta*) x) + label_noise
    W0 (d x d) random with ||W0 x|| ~ O(1) per unit, V (d_out x d) fixed random readout, Delta* power-law spectrum
    (singular values k^-alpha, ||Delta*||_F = dnorm), x ~ N(0, Sigma_x) with spectrum k^-xalpha (mean 1).
Unlike the linear toy (shared_sstar_toy.py) the Hessian w.r.t. the adapted weight depends on the weights, so the
curvature along the step can adapt to the step size. Same optimizers (sgd / polar / polora / adam), same S(t) =
||B dA + dB A||_F, same output format (toy_exponents.py reads it). Population loss is estimated on a fixed held-out
set of n_eval inputs (noise-free teacher), so it measures the excess over the label-noise floor.
"""
import argparse
import json
import math

import torch

from shared_sstar_toy import polar, sstar


def polar_pe8(M):
    """Production polar of CurvatureWhitenLoRA (--polar_method polar_express --muon_ns_steps 8): sigma_max-normalized
    input through optim._polar_express_gram_batched. Unlike the exact SVD polar it does not lift singular values far
    below sigma_max to 1, so a low-numerical-rank input gives a low-effective-rank step."""
    from lora_playground.optim import _polar_express_gram_batched
    s = torch.linalg.matrix_norm(M, ord=2).clamp_min(1e-30).view(-1, 1, 1)
    return _polar_express_gram_batched(M / s, nsteps=8, dtype=torch.float32, pre_norm="none").to(M.dtype)


POLAR = polar


def inv_sqrt_rel(C, delta=1e-3):
    """(C/lam_max + delta I)^-1/2 for a batch of PSD r x r matrices (relative damping, as CurvatureWhitenLoRA)."""
    lam, Vc = torch.linalg.eigh(0.5 * (C + C.transpose(1, 2)))
    lam = lam.clamp_min(0) / lam.amax(-1, keepdim=True).clamp_min(1e-30)
    return (Vc * (lam + delta).rsqrt().unsqueeze(1)) @ Vc.transpose(1, 2)


def diag_inv_sqrt_rel(q, delta=1e-3):
    return (q / q.amax(-1, keepdim=True).clamp_min(1e-30) + delta).rsqrt()


def run(rank, lrs, args, seed, DEV, DT):
    g = torch.Generator(device=DEV).manual_seed(seed)
    d, do = args.d, args.d_out
    rn = lambda *s: torch.randn(*s, generator=g, dtype=DT, device=DEV)
    W0 = rn(d, d) / math.sqrt(d)
    V = rn(do, d) / math.sqrt(d)
    Q1, _ = torch.linalg.qr(rn(d, d))
    Q2, _ = torch.linalg.qr(rn(d, d))
    s = torch.arange(1, d + 1, dtype=DT, device=DEV) ** (-args.alpha)
    s = args.dnorm * s / s.norm()
    Dst = Q1 @ torch.diag(s) @ Q2.T
    lam = torch.arange(1, d + 1, dtype=DT, device=DEV) ** (-args.xalpha)
    lam = lam / lam.mean()
    Qx, _ = torch.linalg.qr(rn(d, d))
    Lx = Qx @ torch.diag(lam.sqrt())
    Wt = W0 + Dst
    Xe = Lx @ rn(d, args.n_eval)
    Ye = V @ torch.tanh(Wt @ Xe)
    L = len(lrs)
    lr = torch.tensor(lrs, dtype=DT, device=DEV).view(L, 1, 1)
    A = (rn(rank, d) / math.sqrt(d)).expand(L, rank, d).clone()
    B = torch.zeros(L, d, rank, dtype=DT, device=DEV)
    mA, mB, vA, vB = torch.zeros_like(A), torch.zeros_like(B), torch.zeros_like(A), torch.zeros_like(B)
    CB = torch.zeros(L, rank, rank, dtype=DT, device=DEV)
    CA = torch.zeros(L, rank, rank, dtype=DT, device=DEV)
    Qd = torch.zeros(L, d, dtype=DT, device=DEV)
    Pd = torch.zeros(L, d, dtype=DT, device=DEV)
    S_hist, loss_at, diag_at = [], {}, {}
    evals = set(args.evals)

    def pop_loss(A, B):
        out = []
        for i in range(0, L, 8):
            Z = (W0 + B[i:i + 8] @ A[i:i + 8]) @ Xe
            out.append(0.5 * (V @ torch.tanh(Z) - Ye).square().sum((1, 2)) / args.n_eval)
        return torch.cat(out)

    for t in range(1, args.steps + 1):
        X = Lx @ rn(d, args.batch)
        Y = V @ torch.tanh(Wt @ X) + args.noise * rn(do, args.batch)
        Z = (W0 + B @ A) @ X                                   # L x d x b
        H = torch.tanh(Z)
        R = V @ H - Y                                          # L x do x b
        dZ = (V.T @ R) * (1 - H * H) / args.batch
        G = dZ @ X.T                                           # dL/dW, L x d x d
        GA, GB = B.transpose(1, 2) @ G, G @ A.transpose(1, 2)
        if args.opt in ("sgd", "polar", "polora"):
            mA = args.beta * mA + GA
            mB = args.beta * mB + GB
            if args.opt == "sgd":
                dA, dB = -lr * mA, -lr * mB
            elif args.opt == "polar":
                dA, dB = -lr * polar(mA), -lr * polar(mB)
            else:
                rho = lr / (torch.linalg.matrix_norm(A, ord=2) + torch.linalg.matrix_norm(B, ord=2)).view(L, 1, 1)
                dA, dB = -rho * POLAR(mA), -rho * POLAR(mB)
        elif args.opt == "polora_w":
            # PoLoRA (optim.CurvatureWhitenLoRA, kl-diag-polar): whiten -> polar -> unwhiten with a full r x r factor
            # on the small side and a diagonal on the large side, then each factor step rescaled to sigma_max = rho.
            mA = args.beta * mA + GA
            mB = args.beta * mB + GB
            cb = 0.99
            CB = cb * CB + (1 - cb) * GA @ GA.transpose(1, 2)            # r x r   (A's row side)
            CA = cb * CA + (1 - cb) * GB.transpose(1, 2) @ GB            # r x r   (B's column side)
            Qd = cb * Qd + (1 - cb) * GA.square().sum(1)                 # d_in diag
            Pd = cb * Pd + (1 - cb) * GB.square().sum(2)                 # d_out diag
            CBi, CAi = inv_sqrt_rel(CB), inv_sqrt_rel(CA)
            qi = diag_inv_sqrt_rel(Qd).unsqueeze(1)                       # L x 1 x d
            pi = diag_inv_sqrt_rel(Pd).unsqueeze(2)                       # L x d x 1
            rA = CBi @ POLAR(CBi @ mA * qi) * qi
            rB = pi * POLAR(pi * mB @ CAi) @ CAi
            rho = lr / (torch.linalg.matrix_norm(A, ord=2) + torch.linalg.matrix_norm(B, ord=2)).view(L, 1, 1)
            sA = torch.linalg.matrix_norm(rA, ord=2).clamp_min(1e-30).view(L, 1, 1)
            sB = torch.linalg.matrix_norm(rB, ord=2).clamp_min(1e-30).view(L, 1, 1)
            dA, dB = -rho * rA / sA, -rho * rB / sB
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
            # step-geometry diagnostics (real anchors from optim_pairs at eta*: S/lr 1.68 r16, 2.34 r256;
            # touched fractions (||B dA||/(rho||B||_F))^2 ~0.5 r16, 0.05 r256; (||dB A||/(rho||A||_F))^2 ~0.5, 0.26)
            sA_, sB_ = torch.linalg.matrix_norm(A, ord=2), torch.linalg.matrix_norm(B, ord=2)
            rho_ = lr.view(L) / (sA_ + sB_)
            nA, nB = torch.linalg.matrix_norm(A), torch.linalg.matrix_norm(B)
            sr = lambda M: (M.square().sum((1, 2)) / torch.linalg.matrix_norm(M, ord=2).square().clamp_min(1e-30))
            diag_at[t] = {"S_over_lr": (torch.linalg.matrix_norm(U) / lr.view(L)).tolist(),
                          "frac_BdA": (torch.linalg.matrix_norm(B @ dA) / (rho_ * nB)).square().tolist(),
                          "frac_dBA": (torch.linalg.matrix_norm(dB @ A) / (rho_ * nA)).square().tolist(),
                          "srank_dA": sr(dA).tolist(), "srank_dB": sr(dB).tolist(),
                          "srank_A": sr(A).tolist(), "srank_B": sr(B).tolist()}
    S = torch.stack(S_hist)
    return {T: {"loss": [x if math.isfinite(x) else float("inf") for x in loss_at[T].tolist()],
                "Sbar": S[:T].mean(0).tolist(), **diag_at[T]} for T in loss_at}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--d", type=int, default=512)
    p.add_argument("--d_out", type=int, default=64)
    p.add_argument("--ranks", type=str, default="4,16,64")
    p.add_argument("--opt", choices=["sgd", "polar", "polora", "polora_w", "adam"], default="adam")
    p.add_argument("--lr_min", type=float, default=1e-5)
    p.add_argument("--lr_max", type=float, default=1.0)
    p.add_argument("--n_lr", type=int, default=24)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--evals", type=str, default="100,300,1000,3000")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--xalpha", type=float, default=1.0)
    p.add_argument("--dnorm", type=float, default=3.0, help="||Delta*||_F (||W0||_F ~ sqrt(d))")
    p.add_argument("--beta", type=float, default=0.9)
    p.add_argument("--n_eval", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--polar_impl", choices=["svd", "pe8"], default="svd",
                   help="svd = exact polar on nonzero singular directions; pe8 = production polar_express, 8 steps")
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()
    args.evals = [int(x) for x in args.evals.split(",")]
    global POLAR
    POLAR = polar_pe8 if args.polar_impl == "pe8" else polar
    DEV = args.device
    DT = torch.float32 if DEV != "cpu" else torch.float64
    lrs = [args.lr_min * (args.lr_max / args.lr_min) ** (i / (args.n_lr - 1)) for i in range(args.n_lr)]
    res = {}
    for r in [int(x) for x in args.ranks.split(",")]:
        res[r] = run(r, lrs, args, args.seed, DEV, DT)
    print(f"opt={args.opt} d={args.d} alpha={args.alpha} xalpha={args.xalpha} dnorm={args.dnorm} noise={args.noise}")
    for T in args.evals:
        row = {r: sstar(lrs, res[r][T]) + (min(res[r][T]["loss"]),) for r in res}
        print(f"T={T}: " + "  ".join(f"r{r}: S*={v[0]:.4g} eta*={v[1]:.3g} Lmin={v[3]:.4g}" if v[0] else f"r{r}: edge lr={v[1]:.3g}" for r, v in row.items()))
    if args.out:
        json.dump({"args": vars(args), "lrs": lrs, "res": {str(r): {str(T): v for T, v in dd.items()} for r, dd in res.items()}},
                  open(args.out, "w"))


if __name__ == "__main__":
    main()
