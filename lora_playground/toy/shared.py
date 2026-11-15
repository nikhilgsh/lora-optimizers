"""Linear toy for the shared optimal step size S̄* across LoRA rank (docs/notes/shared_step_size.md), plus the helpers
shared by the shared_sstar toy family (shared_nl, shared_ce, shared_cenorm, shared_deep). Ported from
scripts/toy/shared_sstar_toy.py: same seed -> same instance, trajectory and output JSON.

One linear layer, teacher-student least squares, LoRA adapter Delta = B A (A: r x d, B: d x r, B0 = 0, PEFT init):
    y = W* x + label_noise,   x ~ N(0, Sigma_x),   loss(Delta) = 1/2 E||(Delta - W*) x||^2   (population, closed form)
W* has singular values s_k = k^(-alpha) (full rank), so higher rank reaches lower loss, as in the real runs.
Minibatch gradient G = (Delta - W*) X Xᵀ/b - E Xᵀ/b at batch b, factor gradients G_A = Bᵀ G, G_B = G Aᵀ.

Optimizers (all run batched over a log grid of lr):
    sgd     : momentum m <- beta m + G_factor, step = -lr * m
    polar   : momentum m <- beta m + G_factor, step = -lr * polar(m) per factor            (Product-Muon / Dimuon-like)
    polora  : momentum, polar(m) per factor scaled to sigma_max = rho = lr / (sigma_max(A) + sigma_max(B)) (the PoLoRA
              step-size rule, optim.CurvatureWhitenLoRA; its diagonal/Kronecker whitening is omitted), so ||U||_2 <= lr
    polora_w: polora with the PoLoRA whitening (Whitener below)
    adam    : Adam on A and B (bias-corrected, eps 1e-8)
S(t) = ||B0 dA + dB A0||_F per step (first-order merged step, same definition as the real runs).
S̄*(T): per rank, argmin over the lr grid of loss(T), refined by a quadratic in log S̄(0..T) through the 3 best points.
polar is the exact SVD polar (lora_playground.toy.linalg.polar_svd).

Spectral norms in this family are exact (torch.linalg.matrix_norm(ord=2)): the toys are small, run in float64 on CPU,
and their outputs are reproduced bit-for-bit from the original scripts, which a power iteration would not do.
"""
import argparse
import json
import math

import torch

from lora_playground.toy.linalg import merged_step_norm
from lora_playground.toy.linalg import polar_svd as polar


# ---------------------------------------------------------------- family helpers

def lr_ladder(a):
    """Geometric lr grid lr_min .. lr_max with n_lr points (the family's grid, float-identical to the old scripts)."""
    return [a.lr_min * (a.lr_max / a.lr_min) ** (i / (a.n_lr - 1)) for i in range(a.n_lr)]


def device_dtype(dev):
    """float64 on CPU, float32 on a GPU (the family's convention)."""
    return torch.float32 if dev != "cpu" else torch.float64


def smax_exact(M):
    """exact batched sigma_max (L,) of L x m x n"""
    # SPECTRAL_OVERRIDE: exact sigma_max reproduces the original toy scripts bit-for-bit (small fp64 toy, not a hot path)
    return torch.linalg.matrix_norm(M, ord=2)


def adam(m, v, G, lr, t, b1=0.9, b2=0.999):
    """One bias-corrected Adam step (eps 1e-8). Returns (m, v, step)."""
    m = b1 * m + (1 - b1) * G
    v = b2 * v + (1 - b2) * G ** 2
    c1, c2 = 1 - b1 ** t, 1 - b2 ** t
    return m, v, -lr * (m / c1) / ((v / c2).sqrt() + 1e-8)


def polora_rho(A, B, lr):
    """PoLoRA factor-step spectral norm rho = lr / (sigma_max(A) + sigma_max(B)), L x 1 x 1."""
    return lr / (smax_exact(A) + smax_exact(B)).view(A.shape[0], 1, 1)


def inv_sqrt_rel(C, delta=1e-3):
    """(C/lam_max + delta I)^-1/2 for a batch of PSD r x r matrices (relative damping, as CurvatureWhitenLoRA)."""
    lam, Vc = torch.linalg.eigh(0.5 * (C + C.transpose(1, 2)))
    lam = lam.clamp_min(0) / lam.amax(-1, keepdim=True).clamp_min(1e-30)
    return (Vc * (lam + delta).rsqrt().unsqueeze(1)) @ Vc.transpose(1, 2)


def diag_inv_sqrt_rel(q, delta=1e-3):
    return (q / q.amax(-1, keepdim=True).clamp_min(1e-30) + delta).rsqrt()


class Whitener:
    """PoLoRA whitening (optim.CurvatureWhitenLoRA, kl-diag-polar): whiten -> polar -> unwhiten with a full r x r factor
    on the small side and a diagonal on the large side, then each factor step rescaled to sigma_max = rho.
    EMA state: CB (r x r, A's row side), CA (r x r, B's column side), Qd (d_in diag), Pd (d_out diag), each
    X <- keep X + new * (statistic)."""

    def __init__(self, L, rank, d_in, d_out, dt, dev, keep=0.99, new=0.01):
        self.CB = torch.zeros(L, rank, rank, dtype=dt, device=dev)
        self.CA = torch.zeros(L, rank, rank, dtype=dt, device=dev)
        self.Qd = torch.zeros(L, d_in, dtype=dt, device=dev)
        self.Pd = torch.zeros(L, d_out, dtype=dt, device=dev)
        self.keep, self.new = keep, new

    def step(self, mA, mB, GA, GB, A, B, lr, polar_fn=polar):
        """factor steps (dA, dB) from the momenta mA, mB, after updating the EMAs with this step's GA, GB"""
        k, n = self.keep, self.new
        self.CB = k * self.CB + n * GA @ GA.transpose(1, 2)
        self.CA = k * self.CA + n * GB.transpose(1, 2) @ GB
        self.Qd = k * self.Qd + n * GA.square().sum(1)
        self.Pd = k * self.Pd + n * GB.square().sum(2)
        CBi, CAi = inv_sqrt_rel(self.CB), inv_sqrt_rel(self.CA)
        qi, pi = diag_inv_sqrt_rel(self.Qd).unsqueeze(1), diag_inv_sqrt_rel(self.Pd).unsqueeze(2)
        rA = CBi @ polar_fn(CBi @ mA * qi) * qi
        rB = pi * polar_fn(pi * mB @ CAi) @ CAi
        rho = polora_rho(A, B, lr)
        L = A.shape[0]
        dA = -rho * rA / smax_exact(rA).clamp_min(1e-30).view(L, 1, 1)
        dB = -rho * rB / smax_exact(rB).clamp_min(1e-30).view(L, 1, 1)
        return dA, dB


def sstar(lrs, rec):
    """(S̄*, eta*, status) of one ladder record: quadratic vertex in log S̄ and in log lr through the 3 grid points
    around the lowest finite loss; status "edge" (S̄* None, eta* = grid lr) when the minimum is a grid end."""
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


def finite_or_inf(x):
    """list of floats with non-finite entries replaced by inf (the family's loss convention)"""
    return [v if math.isfinite(v) else float("inf") for v in x]


def report(lrs, res, evals):
    """per eval step: S̄*, eta*, Lmin per rank (or the edge lr)"""
    for T in evals:
        row = {r: sstar(lrs, res[r][T]) + (min(res[r][T]["loss"]),) for r in res}
        print(f"T={T}: " + "  ".join(f"r{r}: S*={v[0]:.4g} eta*={v[1]:.3g} Lmin={v[3]:.4g}" if v[0] else f"r{r}: edge lr={v[1]:.3g}" for r, v in row.items()))


def dump(a, lrs, res):
    """write {"args", "lrs", "res": {rank: {T: record}}} to a.out (no-op without --out)"""
    if a.out:
        json.dump({"args": vars(a), "lrs": lrs, "res": {str(r): {str(T): v for T, v in dd.items()} for r, dd in res.items()}},
                  open(a.out, "w"))


def ladders(a, run, done_msg=False):
    """{rank: run(rank, lrs, a)} over a.ranks; returns (lrs, res)"""
    lrs = lr_ladder(a)
    res = {}
    for r in [int(x) for x in a.ranks.split(",")]:
        res[r] = run(r, lrs, a)
        if done_msg:
            print(f"rank {r} done", flush=True)
    return lrs, res


# ---------------------------------------------------------------- linear shared_sstar toy

def run(rank, lrs, args, seed=None):
    seed = args.seed if seed is None else seed
    DEV = args.device
    DT = device_dtype(DEV)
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
    W = Whitener(L, rank, d, d, DT, DEV) if args.opt == "polora_w" else None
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
        if args.opt == "adam":
            mA, vA, dA = adam(mA, vA, GA, lr, t)
            mB, vB, dB = adam(mB, vB, GB, lr, t)
        else:
            mA = args.beta * mA + GA
            mB = args.beta * mB + GB
            if args.opt == "sgd":
                dA, dB = -lr * mA, -lr * mB
            elif args.opt == "polora":
                rho = polora_rho(A, B, lr)
                dA, dB = -rho * polar(mA), -rho * polar(mB)
            elif args.opt == "polar":
                dA, dB = -lr * polar(mA), -lr * polar(mB)
            else:                                                                        # polora_w
                dA, dB = W.step(mA, mB, GA, GB, A, B, lr)
        S_hist.append(merged_step_norm(A, B, dA, dB))
        A = A + dA
        B = B + dB
        if t in evals:
            loss_at[t] = pop_loss(A, B).clone()
    S = torch.stack(S_hist)                                                              # steps x L
    nsr = lambda T: torch.stack([v for t_, v in gn if T / 2 < t_ <= T]).mean(0).tolist()
    return {T: {"loss": loss_at[T].tolist(), "Sbar": S[:T].mean(0).tolist(), "gnoise": nsr(T)} for T in loss_at}


def add_args(p):
    """CLI flags (identical to the former scripts/toy/shared_sstar_toy.py)"""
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
    return p


def parse(argv=None):
    a = add_args(argparse.ArgumentParser()).parse_args(argv)
    a.evals = [int(x) for x in a.evals.split(",")]
    return a


def main(argv=None):
    args = parse(argv)
    torch.set_num_threads(8)
    lrs, res = ladders(args, run)
    print(f"opt={args.opt} d={args.d} alpha={args.alpha} xalpha={args.xalpha} batch={args.batch} noise={args.noise}")
    for T in args.evals:
        row = {}
        for r in res:
            s, l, st = sstar(lrs, res[r][T])
            row[r] = (s, l, st, min(x for x in res[r][T]["loss"] if math.isfinite(x)))
        print(f"T={T}: " + "  ".join(f"r{r}: S*={v[0]:.4g} eta*={v[1]:.3g} S*/eta*={v[0] / v[1]:.3g} Lmin={v[3]:.4g}" if v[0] else f"r{r}: edge lr={v[1]:.3g}" for r, v in row.items()))
    dump(args, lrs, res)
