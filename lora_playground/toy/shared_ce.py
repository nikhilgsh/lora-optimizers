"""Cross-entropy toy for the shared optimal step size S̄* across LoRA rank (softmax over K classes, as an LM's token loss).
Ported from scripts/toy/shared_sstar_ce.py (same seed -> same instance, trajectory and output JSON).

    student logits z = (W0 + B A) x          teacher logits z* = (W0 + D*) x,   label y ~ softmax(z* / temp)
    W0 (K x d) random with logit scale `w0scale`, D* power-law spectrum (k^-alpha, ||D*||_F = dnorm),
    x ~ N(0, Sigma_x) (spectrum k^-xalpha, mean 1). Loss = cross-entropy on sampled labels (the sampling is the noise).
Unlike the squared-error toys the Hessian depends on the predicted probabilities, so the curvature along the step can
move with the trajectory. Population loss: CE against the teacher's full distribution on a fixed held-out input set,
minus the teacher entropy (= KL(teacher || student), so 0 is perfect).
Per lr (batched): S(t) = ||B dA + dB A||_F; at each eval T, along the factor path of the step just taken:
    a = 4 f(1/2) - f(1), b = 2 (f(1) - 2 f(1/2)), kappa = 2 b / S^2, t* = -a / (2 b)   (as train.py's loss_delta probe).
Optimizers: adam, polora_w (PoLoRA whitening, lora_playground.toy.shared.Whitener). Output format as the linear toy.
"""
import argparse
import math

import torch

from lora_playground.toy.linalg import log_softmax_cls, merged_step_norm
from lora_playground.toy.shared import Whitener, adam, device_dtype, dump, finite_or_inf, ladders, report


def add_args(p):
    """CLI flags (identical to the former scripts/toy/shared_sstar_ce.py)"""
    p.add_argument("--d", type=int, default=1024)
    p.add_argument("--K", type=int, default=1024, help="number of classes (vocab)")
    p.add_argument("--ranks", type=str, default="4,16,64")
    p.add_argument("--opt", choices=["adam", "polora_w"], default="adam")
    p.add_argument("--lr_min", type=float, default=1e-5)
    p.add_argument("--lr_max", type=float, default=3e-2)
    p.add_argument("--n_lr", type=int, default=13)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--evals", type=str, default="100,300,1000,3000")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--xalpha", type=float, default=1.0)
    p.add_argument("--dnorm", type=float, default=8.0)
    p.add_argument("--w0scale", type=float, default=2.0, help="std of base logits")
    p.add_argument("--n_eval", type=int, default=2048)
    p.add_argument("--probe_window", type=int, default=20, help="steps before each eval averaged in the one-step probe")
    p.add_argument("--beta", type=float, default=0.9)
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
    print(f"ce opt={args.opt} d={args.d} K={args.K} alpha={args.alpha} dnorm={args.dnorm} w0scale={args.w0scale} batch={args.batch}")
    report(lrs, res, args.evals)
    dump(args, lrs, res)


def run(rank, lrs, args):
    DEV = args.device
    DT = device_dtype(DEV)
    g = torch.Generator(device=DEV).manual_seed(args.seed)
    d, K, L = args.d, args.K, len(lrs)
    rn = lambda *s: torch.randn(*s, generator=g, dtype=DT, device=DEV)
    W0 = args.w0scale * rn(K, d) / math.sqrt(d)
    s = torch.arange(1, min(K, d) + 1, dtype=DT, device=DEV) ** (-args.alpha)
    s = args.dnorm * s / s.norm() / math.sqrt(d)            # D* x has per-logit std ~ dnorm/sqrt(K) for unit x
    Q1, _ = torch.linalg.qr(rn(K, K))
    Q2, _ = torch.linalg.qr(rn(d, d))
    Dst = (Q1[:, :len(s)] * s) @ Q2[:, :len(s)].T * math.sqrt(d)
    lam = torch.arange(1, d + 1, dtype=DT, device=DEV) ** (-args.xalpha)
    lam = lam / lam.mean()
    Qx, _ = torch.linalg.qr(rn(d, d))
    Lx = Qx @ torch.diag(lam.sqrt())
    Wt = W0 + Dst
    Xe = Lx @ rn(d, args.n_eval)
    Pe = torch.softmax(Wt @ Xe, dim=0)                         # K x n teacher distribution
    He = -(Pe * torch.log(Pe.clamp_min(1e-30))).sum(0).mean()  # teacher entropy
    lr = torch.tensor(lrs, dtype=DT, device=DEV).view(L, 1, 1)
    A = (rn(rank, d) / math.sqrt(d)).expand(L, rank, d).clone()
    B = torch.zeros(L, K, rank, dtype=DT, device=DEV)
    mA, mB, vA, vB = torch.zeros_like(A), torch.zeros_like(B), torch.zeros_like(A), torch.zeros_like(B)
    W = Whitener(L, rank, d, K, DT, DEV)

    W0Xe = W0 @ Xe                                              # base logits on the eval set, computed once

    def pop_loss(A, B):
        out = []
        for i in range(0, L, 4):
            Z = W0Xe + B[i:i + 4] @ (A[i:i + 4] @ Xe)
            out.append(-(Pe * torch.log_softmax(Z, dim=1)).sum(1).mean(-1) - He)
        return torch.cat(out)

    W0d, Xed, Ped = W0.double(), Xe.double(), Pe.double()
    Hed = -(Ped * torch.log(Ped.clamp_min(1e-300))).sum(0).mean()
    W0Xed = W0d @ Xed                                           # float64 base logits, computed once (was per call)

    def pop_loss64(A, B):
        out = []
        for i in range(0, L, 2):
            Z = W0Xed + B[i:i + 2].double() @ (A[i:i + 2].double() @ Xed)
            out.append(-(Ped * log_softmax_cls(Z, dim=1)).sum(1).mean(-1) - Hed)
        return torch.cat(out)

    S_hist, loss_at, diag_at, acc = [], {}, {}, {}
    evals = set(args.evals)
    for t in range(1, args.steps + 1):
        X = Lx @ rn(d, args.batch)
        Pt = torch.softmax(Wt @ X, dim=0)
        y = torch.multinomial(Pt.T, 1, generator=g).squeeze(1)        # sampled labels
        Yoh = torch.nn.functional.one_hot(y, K).T.to(DT)               # K x b
        Z = W0 @ X + B @ (A @ X)                                        # L x K x b
        R = (torch.softmax(Z, dim=1) - Yoh) / args.batch                # dL/dz
        GA = (B.transpose(1, 2) @ R) @ X.T
        GB = R @ (A @ X).transpose(1, 2)
        if args.opt == "adam":
            mA, vA, dA = adam(mA, vA, GA, lr, t)
            mB, vB, dB = adam(mB, vB, GB, lr, t)
        else:
            mA = args.beta * mA + GA; mB = args.beta * mB + GB
            dA, dB = W.step(mA, mB, GA, GB, A, B, lr)
        Snow = merged_step_norm(A, B, dA, dB)
        S_hist.append(Snow.clone())
        nxt = min([e for e in args.evals if e >= t], default=None)
        if nxt is not None and nxt - t < args.probe_window:
            # one-step probe in float64 (one-step loss changes are ~1e-6, below float32 resolution), averaged over the
            # last probe_window steps before each eval, as the real probe averages a and b over many events
            l0 = pop_loss64(A, B)
            fh = pop_loss64(A + 0.5 * dA, B + 0.5 * dB) - l0
            f1 = pop_loss64(A + dA, B + dB) - l0
            acc.setdefault(nxt, [0, 0, 0, 0])
            acc[nxt][0] += (4 * fh - f1); acc[nxt][1] += 2 * (f1 - 2 * fh)
            acc[nxt][2] += Snow.double().square(); acc[nxt][3] += 1
        if t in evals:
            sa, sb, ss, n = acc[t]
            a, b, s2 = sa / n, sb / n, ss / n
            diag_at[t] = {"a": a.tolist(), "b": b.tolist(), "kappa": (2 * b / s2).tolist(),
                          "t_star": (-a / (2 * b)).tolist(), "S_now": s2.sqrt().tolist(), "probe_n": n}
        A = A + dA
        B = B + dB
        if t in evals:
            loss_at[t] = pop_loss(A, B)
            ent = []
            for i in range(0, L, 4):
                lp = torch.log_softmax(W0Xe + B[i:i + 4] @ (A[i:i + 4] @ Xe), dim=1)
                ent.append(-(lp.exp() * lp).sum(1).mean(-1))
            diag_at[t]["student_entropy"] = torch.cat(ent).tolist()
            diag_at[t]["teacher_entropy"] = He.item()
    S = torch.stack(S_hist)
    return {T: {"loss": finite_or_inf(loss_at[T].tolist()), "Sbar": S[:T].mean(0).tolist(), **diag_at[T]} for T in loss_at}
