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
    p.add_argument("--opt", choices=["sgd", "signsgd", "adam", "polora_w"], default="adam")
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
    p.add_argument("--freeze_A", action="store_true", help="train B only; A stays at its random init")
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
    U_SPLIT_K = [k for k in (1, 4, 16, 64) if k <= d]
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

    def pop_lossW64(A, B, D):
        """float64 population loss at W0 + B A + D (D dense, L x d x d)."""
        out = []
        for i in range(0, L, 2):
            Z = Vd @ NORM((W0d + B[i:i + 2].double() @ A[i:i + 2].double() + D[i:i + 2]) @ Xed)
            out.append(-(Ped * torch.log_softmax(Z, dim=1)).sum(1).mean(-1) - Hed)
        return torch.cat(out)

    def kappa_along(A, B, D):
        l0 = pop_lossW64(A, B, 0 * D)
        fh = pop_lossW64(A, B, 0.5 * D) - l0
        f1 = pop_lossW64(A, B, D) - l0
        return 2 * (2 * (f1 - 2 * fh)) / D.square().sum((1, 2))

    gp = torch.Generator(device=DEV).manual_seed(args.seed + 777)     # second-draw stream (does not perturb training)

    def sample(gen):
        X = Lx @ torch.randn(d, args.batch, generator=gen, dtype=DT, device=DEV)
        Pt = torch.softmax(V @ NORM(Wt @ X), dim=0)
        y = torch.multinomial(Pt.T, 1, generator=gen).squeeze(1)
        return X, torch.nn.functional.one_hot(y, K).T.to(DT)

    last_grad = {}

    def grads(A, B, X, Yoh):
        U_ = W0 @ X + B @ (A @ X)                                     # L x d x b
        if args.norm == "rms":
            n = U_.square().mean(-2, keepdim=True).add(1e-12).sqrt()  # L x 1 x b
            H = U_ / n
        else:
            H = U_
        Gh = V.T @ ((torch.softmax(V @ H, dim=1) - Yoh) / args.batch)  # dL/dh
        Gu = (Gh - H * (H * Gh).mean(-2, keepdim=True)) / n if args.norm == "rms" else Gh   # through RMSNorm
        last_grad["Gu"], last_grad["X"] = Gu, X                          # for the merged-weight gradient G_W = Gu X^T
        return (B.transpose(1, 2) @ Gu) @ X.T, Gu @ (A @ X).transpose(1, 2)

    S_hist, loss_at, diag_at, acc = [], {}, {}, {}
    evals = set(args.evals)
    for t in range(1, args.steps + 1):
        X, Yoh = sample(g)
        GA, GB = grads(A, B, X, Yoh)
        mA_prev, mB_prev = mA, mB
        if args.opt == "sgd":
            mA = args.beta * mA + GA; mB = args.beta * mB + GB
            dA, dB = -lr * mA, -lr * mB
        elif args.opt == "signsgd":
            # signSGD with momentum: per-coordinate step of fixed size lr (Adam without the second moment)
            mA = args.beta * mA + (1 - args.beta) * GA; mB = args.beta * mB + (1 - args.beta) * GB
            dA, dB = -lr * torch.sign(mA), -lr * torch.sign(mB)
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
        if args.freeze_A:
            dA = torch.zeros_like(dA)
        Snow = torch.linalg.matrix_norm(B @ dA + dB @ A)
        S_hist.append(Snow.clone())
        nxt = min([e for e in args.evals if e >= t], default=None)
        if nxt is not None and nxt - t < args.probe_window:
            l0 = pop_loss64(A, B)
            fh = pop_loss64(A + 0.5 * dA, B + 0.5 * dB) - l0
            f1 = pop_loss64(A + dA, B + dB) - l0
            if nxt not in acc:
                acc[nxt] = [0, 0, 0, 0, 0, l0.clone(), 0, 0, 0, 0, 0, 0, 0, 0, 0]  # ..., g decomposition, gradient sizes, signal/noise, per-column
            acc[nxt][0] += 4 * fh - f1; acc[nxt][1] += 2 * (f1 - 2 * fh)
            acc[nxt][2] += Snow.double().square(); acc[nxt][3] += 1; acc[nxt][4] += f1
            # input-side energy split of the merged step U = B dA + dB A: fraction of ||U||_F^2 on the top-k
            # eigendirections of Sigma_x (k in U_SPLIT_K; k=1 is ||U q1||^2 / ||U||_F^2)
            Ud = (B @ dA + dB @ A).double()
            cum = (Ud @ Qx[:, :U_SPLIT_K[-1]].double()).square().sum(1).cumsum(-1)           # L x kmax
            acc[nxt][10] += cum[:, [k - 1 for k in U_SPLIT_K]] / Ud.square().sum((1, 2)).unsqueeze(1)
            # Frobenius decomposition of the merged step, raw (divide by lr^2 offline): [||B dA||^2,
            # sum_k ||b_k||^2 ||dA_k||^2, ||dB A||^2, sum_k ||dB_k||^2 ||a_k||^2, ||U||^2, ||A||_F^2, ||B||_F^2].
            # Entry 0 / entry 1 (2 / 3) is 1 when the r rank-one terms b_k dA_k^T (dB_k a_k^T) are mutually orthogonal.
            BdA, dBA = (B @ dA).double(), (dB @ A).double()
            diagA = (B.double().square().sum(1) * dA.double().square().sum(2)).sum(1)           # sum_k ||b_k||^2 ||dA_k||^2
            diagB = (dB.double().square().sum(1) * A.double().square().sum(2)).sum(1)           # sum_k ||dB_k||^2 ||a_k||^2
            acc[nxt][11] += torch.stack([BdA.square().sum((1, 2)), diagA, dBA.square().sum((1, 2)), diagB,
                                         Ud.square().sum((1, 2)), A.double().square().sum((1, 2)),
                                         B.double().square().sum((1, 2))], 1)
            # gradient sizes at this step (the batch that produced GA, GB): ||G_W||_F^2 with G_W = Gu X^T the
            # merged-weight gradient, ||G_B||_1, ||G_B||_F^2, ||G_A||_1, ||G_A||_F^2
            GW = (last_grad["Gu"] @ last_grad["X"].T).double()
            acc[nxt][12] += torch.stack([GW.square().sum((1, 2)), GB.double().abs().sum((1, 2)), GB.double().square().sum((1, 2)),
                                         GA.double().abs().sum((1, 2)), GA.double().square().sum((1, 2))], 1)
            if args.norm == "none":
                # population gradient on the merged weight, closed form for --norm none: G_pop = V^T (softmax(Z) - P) Xe^T / n,
                # Z = V W Xe over the eval set Xe with teacher probabilities P (the same population pop_loss64 uses).
                # mu = G_pop A^T (B's population gradient), xi = G_B - mu (batch noise), sig = rms(xi). Logged:
                # [||mu||_F^2, ||G_pop||_F^2, sig^2, <mu, sign(G_B)> (= -a/lr to first order),
                #  sum mu erf(|mu|/(sig sqrt 2)) sign... i.e. sum |mu| erf(|mu|/(sig sqrt 2)) (Gaussian-noise prediction of it)]
                Gp = []
                for i in range(0, L, 2):
                    W_ = W0d + B[i:i + 2].double() @ A[i:i + 2].double()
                    Rz = (torch.softmax(Vd @ (W_ @ Xed), dim=1) - Ped) / Xed.shape[-1]
                    Gp.append(Vd.T @ Rz @ Xed.T)
                Gp = torch.cat(Gp)
                mu = Gp @ A.double().transpose(1, 2)                         # B's population gradient
                xi = GB.double() - mu
                sig = xi.square().mean((1, 2)).sqrt()
                pred = (mu.abs() * torch.erf(mu.abs() / (sig.view(L, 1, 1) * math.sqrt(2)))).sum((1, 2))
                muA = B.double().transpose(1, 2) @ Gp                        # A's population gradient
                sigA = (GA.double() - muA).square().mean((1, 2)).sqrt()
                predA = (muA.abs() * torch.erf(muA.abs() / (sigA.view(L, 1, 1) * math.sqrt(2)).clamp_min(1e-300))).sum((1, 2))
                # per column k of B, sorted by population energy e_k = ||mu_k||^2 (descending):
                # [e_k, gain_k = <mu_k, sign(G_B,k)>, noise_k = mean xi_k^2]  -> L x 3 x r
                e_k = mu.square().sum(1); g_k = (mu * torch.sign(GB.double())).sum(1); n_k = xi.square().mean(1)
                order = torch.argsort(e_k, dim=1, descending=True)
                acc[nxt][14] += torch.stack([e_k.gather(1, order), g_k.gather(1, order), n_k.gather(1, order)], 1)
                acc[nxt][13] += torch.stack([mu.square().sum((1, 2)), Gp.square().sum((1, 2)), sig.square(),
                                             (mu * torch.sign(GB.double())).sum((1, 2)), pred,
                                             muA.square().sum((1, 2)), sigA.square(),
                                             (muA * torch.sign(GA.double())).sum((1, 2)), predA], 1)
            if args.opt == "sgd":
                # second fresh draw from the same state: noise fraction f^2 = N^2/||U||^2 with N^2 = ||U1 - U2||^2 / 2,
                # and curvature along the mean step (drift) and along the half-difference (noise), in W space
                X2, Y2 = sample(gp)
                GA2, GB2 = grads(A, B, X2, Y2)
                dA2, dB2 = -lr * (args.beta * mA_prev + GA2), -lr * (args.beta * mB_prev + GB2)
                U1 = (B @ dA + dB @ A).double(); U2 = (B @ dA2 + dB2 @ A).double()
                acc[nxt][6] += (U1 - U2).square().sum((1, 2)) / 2 / U1.square().sum((1, 2))
                acc[nxt][7] += kappa_along(A, B, 0.5 * (U1 + U2))
                acc[nxt][8] += kappa_along(A, B, 0.5 * (U1 - U2))
                acc[nxt][9] += 1
        A = A + dA
        B = B + dB
        if t in evals:
            loss_at[t] = pop_loss(A, B)
            sa, sb, ss, n_ = acc[t][:4]
            a, b, s2 = sa / n_, sb / n_, ss / n_
            Wn = torch.linalg.matrix_norm(W0 + B @ A)
            l_end = pop_loss64(A, B)
            Ze = V @ NORM(W0 @ Xe + B @ (A @ Xe))
            lp = torch.log_softmax(Ze, dim=1)
            diag_at[t] = {"a": a.tolist(), "b": b.tolist(), "kappa": (2 * b / s2).tolist(),
                          "t_star": (-a / (2 * b)).tolist(), "S_now": s2.sqrt().tolist(), "probe_n": n_,
                          "W_fro": Wn.tolist(), "teacher_entropy": He.item(),
                          # telescoping check: sum of the window's one-step f(1) must equal the window's loss change
                          "telescope_err": (acc[t][4] - (l_end - acc[t][5])).tolist(),
                          "window_dloss": (l_end - acc[t][5]).tolist(),
                          "BA_fro": torch.linalg.matrix_norm(B @ A).tolist(),
                          "n2": ((W0 @ Xe + B @ (A @ Xe)).square().sum(1).mean(-1) / d).tolist(),
                          "student_entropy": (-(lp.exp() * lp).sum(1).mean(-1)).tolist(),
                          "logit_std": Ze.std(dim=1).mean(-1).tolist(),
                          "U_split_k": U_SPLIT_K, "U_topk_frac": (acc[t][10] / n_).tolist(),
                          # window means, raw: ||B dA||^2, sum_k ||b_k||^2||dA_k||^2, ||dB A||^2,
                          # sum_k ||dB_k||^2||a_k||^2, ||U||^2, ||A||_F^2, ||B||_F^2
                          "g_decomp": (acc[t][11] / n_).tolist(),
                          # window means: ||G_W||_F^2, ||G_B||_1, ||G_B||_F^2, ||G_A||_1, ||G_A||_F^2
                          "grad_sizes": (acc[t][12] / n_).tolist()}
            if args.norm == "none":
                # window means: ||mu||^2, ||G_pop||^2, sig^2, <mu, sign(G_B)>, sum |mu| erf(|mu|/(sig sqrt 2)), then the same
                # four for A: ||muA||^2, sigA^2, <muA, sign(G_A)>, its prediction; mu = G_pop A^T, muA = B^T G_pop.
                # <mu, sign(G_B)> + <muA, sign(G_A)> = -a/lr to first order (checked: equal to 4 digits)
                diag_at[t]["signal_noise"] = (acc[t][13] / n_).tolist()
                # per column of B sorted by population energy: [e_k, gain_k, noise_k], window means (L x 3 x r)
                diag_at[t]["col_signal"] = (acc[t][14] / n_).tolist()
            # curvature scales for the edge-limited reading (lora-85): lambda_max(A Sigma_x A^T), lambda_max(M),
            # lambda_max(B^T M B), with M = V^T (diag(pbar) - E[p p^T]) V the student's softmax Hessian pulled back to h
            # (no RMSNorm Jacobian; the runs that use these are --norm none)
            def lmax(Msym):
                # largest eigenvalue, float64; NaN for a diverged lr (non-finite input or no convergence)
                if not torch.isfinite(Msym).all():
                    return float("nan")
                try:
                    return torch.linalg.eigvalsh(Msym.double())[-1].item()
                except torch.linalg.LinAlgError:
                    return float("nan")
            P_ = torch.softmax(Ze, dim=1)                                   # L x K x n
            lmASA, lmM, lmBMB = [], [], []
            specASA, Aq1 = [], []
            q1 = Qx[:, 0]                                                   # top eigenvector of Sigma_x
            for i in range(L):
                AL = A[i] @ Lx
                lmASA.append(lmax(AL @ AL.T))
                G_ = (AL @ AL.T).double()
                try:
                    specASA.append(torch.linalg.eigvalsh(G_).flip(0).tolist() if torch.isfinite(G_).all() else [])
                except torch.linalg.LinAlgError:
                    specASA.append([])
                Aq1.append((A[i] @ q1).square().sum().item())
                Mk = torch.diag(P_[i].mean(-1)) - P_[i] @ P_[i].T / P_.shape[-1]
                M = V.T @ Mk @ V
                lmM.append(lmax(M))
                lmBMB.append(lmax(B[i].T @ M @ B[i]))
            diag_at[t].update({"lam_max_ASA": lmASA, "lam_max_M": lmM, "lam_max_BMB": lmBMB,
                               "spec_ASA": specASA, "Aq1_sq": Aq1, "lam1_Sigma_x": (lam[0]).item()})
            if acc[t][9]:
                k_ = acc[t][9]
                diag_at[t].update({"noise_frac2": (acc[t][6] / k_).tolist(), "kappa_drift": (acc[t][7] / k_).tolist(),
                                   "kappa_noise": (acc[t][8] / k_).tolist()})
    S = torch.stack(S_hist)
    return {T: {"loss": [x if math.isfinite(x) else float("inf") for x in loss_at[T].tolist()],
                "Sbar": S[:T].mean(0).tolist(), **diag_at[T]} for T in loss_at}


if __name__ == "__main__":
    main()
