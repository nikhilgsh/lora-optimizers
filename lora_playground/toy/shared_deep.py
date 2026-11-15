"""Two-layer toy for the shared optimal step size S̄* across LoRA rank: LoRA on BOTH layers of a deep linear net.
Ported from scripts/toy/shared_sstar_deep.py (same seed -> same instance, trajectory and output JSON).

    student  y = (W2 + B2 A2)(W1 + B1 A1) x        teacher  y* = (W2 + D2*)(W1 + D1*) x + label_noise
W1, W2 random orthogonal (d x d), D*_l power-law spectra (k^-alpha, ||D*_l||_F = dnorm), x ~ N(0, Sigma_x).
Unlike the one-layer toys the curvature seen by one layer's step depends on the other (trained) layer, so the
curvature along the step can co-adapt with the step size. Never forms a d x d product: all products go through X.
--act tanh puts a tanh between the layers.

Per lr (batched, Adam): S(t) = sqrt(sum_l ||B_l dA_l + dB_l A_l||_F^2)  (total merged step over the two pairs).
At each eval T, along the factor path of the step just taken (A + s dA, B + s dB for both pairs, s = 1/2, 1, as
train.py's loss_delta probe): a = 4 f(1/2) - f(1), b = 2 (f(1) - 2 f(1/2)), kappa = 2 b / S^2, t* = -a / (2 b).
Output format matches the linear toy (toy_exponents.py reads it) plus kappa / t_star / a / b per lr.
"""
import argparse
import math

import torch

from lora_playground.toy.linalg import merged_step_norm
from lora_playground.toy.shared import adam, device_dtype, dump, finite_or_inf, ladders, report


def add_args(p):
    """CLI flags (identical to the former scripts/toy/shared_sstar_deep.py)"""
    p.add_argument("--d", type=int, default=2048)
    p.add_argument("--ranks", type=str, default="4,16,64")
    p.add_argument("--lr_min", type=float, default=1e-5)
    p.add_argument("--lr_max", type=float, default=3e-3)
    p.add_argument("--n_lr", type=int, default=13)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--evals", type=str, default="100,300,1000,3000")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--xalpha", type=float, default=1.0)
    p.add_argument("--dnorm", type=float, default=1.0)
    p.add_argument("--n_eval", type=int, default=2048)
    p.add_argument("--act", choices=["linear", "tanh"], default="linear")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out", type=str, default=None)
    return p


def parse(argv=None):
    a = add_args(argparse.ArgumentParser()).parse_args(argv)
    a.evals = [int(x) for x in a.evals.split(",")]
    return a


def main(argv=None):
    args = parse(argv)
    lrs, res = ladders(args, run, done_msg=True)
    print(f"deep opt=adam d={args.d} alpha={args.alpha} xalpha={args.xalpha} dnorm={args.dnorm} noise={args.noise}")
    report(lrs, res, args.evals)
    dump(args, lrs, res)


def run(rank, lrs, args):
    DEV = args.device
    DT = device_dtype(DEV)
    g = torch.Generator(device=DEV).manual_seed(args.seed)
    d, L = args.d, len(lrs)
    rn = lambda *s: torch.randn(*s, generator=g, dtype=DT, device=DEV)
    W1, _ = torch.linalg.qr(rn(d, d))
    W2, _ = torch.linalg.qr(rn(d, d))
    s = torch.arange(1, d + 1, dtype=DT, device=DEV) ** (-args.alpha)
    s = args.dnorm * s / s.norm()

    def pl():
        Q1, _ = torch.linalg.qr(rn(d, d)); Q2, _ = torch.linalg.qr(rn(d, d))
        return Q1 @ torch.diag(s) @ Q2.T
    T1, T2 = W1 + pl(), W2 + pl()
    lam = torch.arange(1, d + 1, dtype=DT, device=DEV) ** (-args.xalpha)
    lam = lam / lam.mean()
    Qx, _ = torch.linalg.qr(rn(d, d))
    Lx = Qx @ torch.diag(lam.sqrt())
    Xe = Lx @ rn(d, args.n_eval)
    Ye = T2 @ (torch.tanh(T1 @ Xe) if args.act == "tanh" else T1 @ Xe)
    lr = torch.tensor(lrs, dtype=DT, device=DEV).view(L, 1, 1)
    P = []   # [A1, B1, A2, B2]
    for _ in range(2):
        P.append((rn(rank, d) / math.sqrt(d)).expand(L, rank, d).clone())
        P.append(torch.zeros(L, d, rank, dtype=DT, device=DEV))
    m = [torch.zeros_like(x) for x in P]
    v = [torch.zeros_like(x) for x in P]

    act = torch.tanh if args.act == "tanh" else (lambda z: z)

    def fwd(P, X):
        """returns (H, Y): H = act((W1 + B1 A1) X) is the input of layer 2."""
        A1, B1, A2, B2 = P
        H = act(W1 @ X + B1 @ (A1 @ X))                            # L x d x n
        return H, W2 @ H + B2 @ (A2 @ H)

    def pop_loss(P):
        out = []
        for i in range(0, L, 4):
            Pi = [x[i:i + 4] for x in P]
            _, Y = fwd(Pi, Xe)
            out.append(0.5 * (Y - Ye).square().sum((1, 2)) / args.n_eval)
        return torch.cat(out)

    S_hist, loss_at, diag_at = [], {}, {}
    evals = set(args.evals)
    for t in range(1, args.steps + 1):
        X = Lx @ rn(d, args.batch)
        Y = T2 @ act(T1 @ X) + args.noise * rn(d, args.batch)
        A1, B1, A2, B2 = P
        Z, Yh = fwd(P, X)                                           # Z = layer-2 input (post-activation)
        R = (Yh - Y) / args.batch                                   # dL/dY, L x d x b
        # layer 2: G2 = R Z^T ; layer 1: G1 = (W2'^T R) * act'(.) X^T with W2' = W2 + B2 A2
        GA2 = (B2.transpose(1, 2) @ R) @ Z.transpose(1, 2)
        GB2 = R @ (A2 @ Z).transpose(1, 2)
        Rb = W2.T @ R + A2.transpose(1, 2) @ (B2.transpose(1, 2) @ R)
        if args.act == "tanh":
            Rb = Rb * (1 - Z * Z)
        GA1 = (B1.transpose(1, 2) @ Rb) @ X.T
        GB1 = Rb @ (A1 @ X).transpose(1, 2)
        G = [GA1, GB1, GA2, GB2]
        D = []
        for i in range(4):
            m[i], v[i], step = adam(m[i], v[i], G[i], lr, t)
            D.append(step)
        U1sq = merged_step_norm(A1, B1, D[0], D[1]).square()
        U2sq = merged_step_norm(A2, B2, D[2], D[3]).square()
        Snow = (U1sq + U2sq).sqrt()
        S_hist.append(Snow.clone())
        if t in evals:
            l0 = pop_loss(P)
            fh = pop_loss([x + 0.5 * dx for x, dx in zip(P, D)]) - l0
            f1 = pop_loss([x + dx for x, dx in zip(P, D)]) - l0
            a, b = 4 * fh - f1, 2 * (f1 - 2 * fh)
            diag_at[t] = {"a": a.tolist(), "b": b.tolist(), "kappa": (2 * b / Snow.square()).tolist(),
                          "t_star": (-a / (2 * b)).tolist(), "S_now": Snow.tolist()}
        P = [x + dx for x, dx in zip(P, D)]
        if t in evals:
            loss_at[t] = pop_loss(P)
    S = torch.stack(S_hist)
    return {T: {"loss": finite_or_inf(loss_at[T].tolist()), "Sbar": S[:T].mean(0).tolist(), **diag_at[T]} for T in loss_at}
