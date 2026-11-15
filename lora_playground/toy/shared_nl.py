"""Nonlinear toy for the shared optimal step size S̄* across LoRA rank: LoRA on the first layer of a 2-layer tanh net.
Ported from scripts/toy/shared_sstar_nl.py (same seed -> same instance, trajectory and output JSON).

    student  y = V tanh((W0 + B A) x)       teacher  y* = V tanh((W0 + Delta*) x) + label_noise
    W0 (d x d) random with ||W0 x|| ~ O(1) per unit, V (d_out x d) fixed random readout, Delta* power-law spectrum
    (singular values k^-alpha, ||Delta*||_F = dnorm), x ~ N(0, Sigma_x) with spectrum k^-xalpha (mean 1).
Unlike the linear toy (lora_playground.toy.shared) the Hessian w.r.t. the adapted weight depends on the weights, so the
curvature along the step can adapt to the step size. Same optimizers (sgd / polar / polora / polora_w / adam), same
S(t) = ||B dA + dB A||_F, same output format (toy_exponents.py reads it). Population loss is estimated on a fixed
held-out set of n_eval inputs (noise-free teacher), so it measures the excess over the label-noise floor.
"""
import argparse
import math

import torch

from lora_playground.toy.linalg import merged_step_norm
from lora_playground.toy.shared import (Whitener, adam, device_dtype, dump, finite_or_inf, ladders, polar, polora_rho,
                                        report, smax_exact)


def polar_pe8(M):
    """Production polar of CurvatureWhitenLoRA (--polar_method polar_express --muon_ns_steps 8): sigma_max-normalized
    input through optim._polar_express_gram_batched. Unlike the exact SVD polar it does not lift singular values far
    below sigma_max to 1, so a low-numerical-rank input gives a low-effective-rank step."""
    from lora_playground.optim import _polar_express_gram_batched
    s = smax_exact(M).clamp_min(1e-30).view(-1, 1, 1)
    return _polar_express_gram_batched(M / s, nsteps=8, dtype=torch.float32, pre_norm="none").to(M.dtype)


def run(rank, lrs, args):
    DEV = args.device
    DT = device_dtype(DEV)
    POLAR = polar_pe8 if args.polar_impl == "pe8" else polar      # --polar_impl applies to polora / polora_w only
    g = torch.Generator(device=DEV).manual_seed(args.seed)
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
    W = Whitener(L, rank, d, d, DT, DEV, keep=0.99, new=1 - 0.99)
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
        if args.opt == "adam":
            mA, vA, dA = adam(mA, vA, GA, lr, t)
            mB, vB, dB = adam(mB, vB, GB, lr, t)
        else:
            mA = args.beta * mA + GA
            mB = args.beta * mB + GB
            if args.opt == "sgd":
                dA, dB = -lr * mA, -lr * mB
            elif args.opt == "polar":
                dA, dB = -lr * polar(mA), -lr * polar(mB)
            elif args.opt == "polora":
                rho = polora_rho(A, B, lr)
                dA, dB = -rho * POLAR(mA), -rho * POLAR(mB)
            else:                                              # polora_w
                dA, dB = W.step(mA, mB, GA, GB, A, B, lr, POLAR)
        U = B @ dA + dB @ A if t in evals else None            # dense merged step, at evals only (diagnostics below)
        S_hist.append(merged_step_norm(A, B, dA, dB))
        A = A + dA
        B = B + dB
        if t in evals:
            loss_at[t] = pop_loss(A, B).clone()
            # step-geometry diagnostics (real anchors from optim_pairs at eta*: S/lr 1.68 r16, 2.34 r256;
            # touched fractions (||B dA||/(rho||B||_F))^2 ~0.5 r16, 0.05 r256; (||dB A||/(rho||A||_F))^2 ~0.5, 0.26)
            sA_, sB_ = smax_exact(A), smax_exact(B)
            rho_ = lr.view(L) / (sA_ + sB_)
            nA, nB = torch.linalg.matrix_norm(A), torch.linalg.matrix_norm(B)
            sr = lambda M: (M.square().sum((1, 2)) / smax_exact(M).square().clamp_min(1e-30))
            diag_at[t] = {"S_over_lr": (torch.linalg.matrix_norm(U) / lr.view(L)).tolist(),
                          "frac_BdA": (torch.linalg.matrix_norm(B @ dA) / (rho_ * nB)).square().tolist(),
                          "frac_dBA": (torch.linalg.matrix_norm(dB @ A) / (rho_ * nA)).square().tolist(),
                          "srank_dA": sr(dA).tolist(), "srank_dB": sr(dB).tolist(),
                          "srank_A": sr(A).tolist(), "srank_B": sr(B).tolist()}
    S = torch.stack(S_hist)
    return {T: {"loss": finite_or_inf(loss_at[T].tolist()), "Sbar": S[:T].mean(0).tolist(), **diag_at[T]} for T in loss_at}


def add_args(p):
    """CLI flags (identical to the former scripts/toy/shared_sstar_nl.py)"""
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
    return p


def parse(argv=None):
    a = add_args(argparse.ArgumentParser()).parse_args(argv)
    a.evals = [int(x) for x in a.evals.split(",")]
    return a


def main(argv=None):
    args = parse(argv)
    lrs, res = ladders(args, run)
    print(f"opt={args.opt} d={args.d} alpha={args.alpha} xalpha={args.xalpha} dnorm={args.dnorm} noise={args.noise}")
    report(lrs, res, args.evals)
    dump(args, lrs, res)
