"""Cross-entropy toy with an RMSNorm after the adapted layer (bottom-up toy for the shared optimal step size S̄*).

    u = (W0 + B A) x,   h = u / rms(u)  (RMSNorm, no gain),   logits z = V h,   label y ~ softmax(V h*), h* from W0 + D*
W0 (d x d) random (rows ~ N(0, 1/d)), V (K x d) fixed readout with logit std `vscale`, D* power-law (k^-alpha,
||D*||_F = dnorm), x ~ N(0, Sigma_x). The normalization makes the loss invariant to the scale of u, so the curvature
w.r.t. the adapted weight falls as ||W x|| grows: a candidate for the real runs' kappa_u ~ 1/S on-trajectory.
Same optimizers (adam, polora_w), same S, same float64 window-averaged factor-path probe (a, b, kappa, t*) as
shared_sstar_ce.py; population loss = KL(teacher || student) on a fixed held-out input set.
"""
import argparse
import json
import math

import torch

from shared_sstar_toy import polar, sstar


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--d", type=int, default=1024)
    p.add_argument("--K", type=int, default=1024)
    p.add_argument("--ranks", type=str, default="4,16,64")
    p.add_argument("--opt", choices=["sgd", "adam", "polora_w"], default="adam")
    p.add_argument("--norm", choices=["rms", "none"], default="rms")
    p.add_argument("--lr_min", type=float, default=1e-5)
    p.add_argument("--lr_max", type=float, default=3e-2)
    p.add_argument("--n_lr", type=int, default=13)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--evals", type=str, default="100,300,1000,3000")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--xalpha", type=float, default=1.0)
    p.add_argument("--dnorm", type=float, default=8.0)
    p.add_argument("--vscale", type=float, default=16.0, help="std of teacher logits")
    p.add_argument("--n_eval", type=int, default=2048)
    p.add_argument("--probe_window", type=int, default=20)
    p.add_argument("--beta", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()
    args.evals = [int(x) for x in args.evals.split(",")]
    DEV = args.device
    DT = torch.float32 if DEV != "cpu" else torch.float64
    lrs = [args.lr_min * (args.lr_max / args.lr_min) ** (i / (args.n_lr - 1)) for i in range(args.n_lr)]
    res = {}
    for r in [int(x) for x in args.ranks.split(",")]:
        res[r] = run(r, lrs, args, DEV, DT)
        print(f"rank {r} done", flush=True)
    print(f"cenorm opt={args.opt} d={args.d} K={args.K} alpha={args.alpha} dnorm={args.dnorm} vscale={args.vscale}")
    for T in args.evals:
        row = {r: sstar(lrs, res[r][T]) + (min(res[r][T]["loss"]),) for r in res}
        print(f"T={T}: " + "  ".join(f"r{r}: S*={v[0]:.4g} eta*={v[1]:.3g} Lmin={v[3]:.4g}" if v[0] else f"r{r}: edge lr={v[1]:.3g}" for r, v in row.items()))
    if args.out:
        json.dump({"args": vars(args), "lrs": lrs, "res": {str(r): {str(T): v for T, v in dd.items()} for r, dd in res.items()}},
                  open(args.out, "w"))


def rmsnorm(u):
    return u / u.square().mean(-2, keepdim=True).add(1e-12).sqrt()


def run(rank, lrs, args, DEV, DT):
    from shared_sstar_nl import inv_sqrt_rel, diag_inv_sqrt_rel
    global NORM
    NORM = rmsnorm if args.norm == "rms" else (lambda u: u)
    g = torch.Generator(device=DEV).manual_seed(args.seed)
    d, K, L = args.d, args.K, len(lrs)
    rn = lambda *s: torch.randn(*s, generator=g, dtype=DT, device=DEV)
    W0 = rn(d, d) / math.sqrt(d)
    V = args.vscale * rn(K, d) / math.sqrt(d)
    s = torch.arange(1, d + 1, dtype=DT, device=DEV) ** (-args.alpha)
    s = args.dnorm * s / s.norm()
    Q1, _ = torch.linalg.qr(rn(d, d)); Q2, _ = torch.linalg.qr(rn(d, d))
    Dst = (Q1 * s) @ Q2.T
    lam = torch.arange(1, d + 1, dtype=DT, device=DEV) ** (-args.xalpha)
    lam = lam / lam.mean()
    Qx, _ = torch.linalg.qr(rn(d, d))
    Lx = Qx @ torch.diag(lam.sqrt())
    Wt = W0 + Dst
    Xe = Lx @ rn(d, args.n_eval)
    Pe = torch.softmax(V @ NORM(Wt @ Xe), dim=0)
    He = -(Pe * torch.log(Pe.clamp_min(1e-30))).sum(0).mean()
    W0d, Xed, Vd, Ped = W0.double(), Xe.double(), V.double(), Pe.double()
    Hed = -(Ped * torch.log(Ped.clamp_min(1e-300))).sum(0).mean()
    lr = torch.tensor(lrs, dtype=DT, device=DEV).view(L, 1, 1)
    A = (rn(rank, d) / math.sqrt(d)).expand(L, rank, d).clone()
    B = torch.zeros(L, d, rank, dtype=DT, device=DEV)
    mA, mB, vA, vB = torch.zeros_like(A), torch.zeros_like(B), torch.zeros_like(A), torch.zeros_like(B)
    CB = torch.zeros(L, rank, rank, dtype=DT, device=DEV); CA = torch.zeros_like(CB)
    Qd = torch.zeros(L, d, dtype=DT, device=DEV); Pd = torch.zeros(L, d, dtype=DT, device=DEV)

    def pop_loss(A, B):
        out = []
        for i in range(0, L, 4):
            Z = V @ NORM(W0 @ Xe + B[i:i + 4] @ (A[i:i + 4] @ Xe))
            out.append(-(Pe * torch.log_softmax(Z, dim=1)).sum(1).mean(-1) - He)
        return torch.cat(out)

    def pop_loss64(A, B):
        out = []
        for i in range(0, L, 2):
            Z = Vd @ NORM(W0d @ Xed + B[i:i + 2].double() @ (A[i:i + 2].double() @ Xed))
            out.append(-(Ped * torch.log_softmax(Z, dim=1)).sum(1).mean(-1) - Hed)
        return torch.cat(out)

    S_hist, loss_at, diag_at, acc = [], {}, {}, {}
    evals = set(args.evals)
    for t in range(1, args.steps + 1):
        X = Lx @ rn(d, args.batch)
        Pt = torch.softmax(V @ NORM(Wt @ X), dim=0)
        y = torch.multinomial(Pt.T, 1, generator=g).squeeze(1)
        Yoh = torch.nn.functional.one_hot(y, K).T.to(DT)
        U_ = W0 @ X + B @ (A @ X)                                     # L x d x b
        if args.norm == "rms":
            n = U_.square().mean(-2, keepdim=True).add(1e-12).sqrt()  # L x 1 x b
            H = U_ / n
        else:
            H = U_
        Gh = V.T @ ((torch.softmax(V @ H, dim=1) - Yoh) / args.batch)  # dL/dh
        Gu = (Gh - H * (H * Gh).mean(-2, keepdim=True)) / n if args.norm == "rms" else Gh   # through RMSNorm
        GA = (B.transpose(1, 2) @ Gu) @ X.T
        GB = Gu @ (A @ X).transpose(1, 2)
        if args.opt == "sgd":
            mA = args.beta * mA + GA; mB = args.beta * mB + GB
            dA, dB = -lr * mA, -lr * mB
        elif args.opt == "adam":
            b1, b2 = 0.9, 0.999
            mA = b1 * mA + (1 - b1) * GA; mB = b1 * mB + (1 - b1) * GB
            vA = b2 * vA + (1 - b2) * GA ** 2; vB = b2 * vB + (1 - b2) * GB ** 2
            c1, c2 = 1 - b1 ** t, 1 - b2 ** t
            dA = -lr * (mA / c1) / ((vA / c2).sqrt() + 1e-8)
            dB = -lr * (mB / c1) / ((vB / c2).sqrt() + 1e-8)
        else:
            mA = args.beta * mA + GA; mB = args.beta * mB + GB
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
        Snow = torch.linalg.matrix_norm(B @ dA + dB @ A)
        S_hist.append(Snow.clone())
        nxt = min([e for e in args.evals if e >= t], default=None)
        if nxt is not None and nxt - t < args.probe_window:
            l0 = pop_loss64(A, B)
            fh = pop_loss64(A + 0.5 * dA, B + 0.5 * dB) - l0
            f1 = pop_loss64(A + dA, B + dB) - l0
            acc.setdefault(nxt, [0, 0, 0, 0])
            acc[nxt][0] += 4 * fh - f1; acc[nxt][1] += 2 * (f1 - 2 * fh)
            acc[nxt][2] += Snow.double().square(); acc[nxt][3] += 1
        A = A + dA
        B = B + dB
        if t in evals:
            loss_at[t] = pop_loss(A, B)
            sa, sb, ss, n_ = acc[t]
            a, b, s2 = sa / n_, sb / n_, ss / n_
            Wn = torch.linalg.matrix_norm(W0 + B @ A)
            diag_at[t] = {"a": a.tolist(), "b": b.tolist(), "kappa": (2 * b / s2).tolist(),
                          "t_star": (-a / (2 * b)).tolist(), "S_now": s2.sqrt().tolist(), "probe_n": n_,
                          "W_fro": Wn.tolist(), "teacher_entropy": He.item()}
    S = torch.stack(S_hist)
    return {T: {"loss": [x if math.isfinite(x) else float("inf") for x in loss_at[T].tolist()],
                "Sbar": S[:T].mean(0).tolist(), **diag_at[T]} for T in loss_at}


if __name__ == "__main__":
    main()
