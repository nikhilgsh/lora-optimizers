"""Does the rank dependence of the optimal step vanish when LoRA rank exceeds the noise dimension D?
And which step measure is rank-free in each regime: S_F = ||U||_F, S_x = ||U Sigma_x^1/2||_F, S_2 = ||U||_2, or
S_mix = S_F^f S_x^(1-f) with f the exact noise fraction of the step?

Linear teacher-student toy (population: lora_playground.toy.population, same instance draws as toy.py linear), LoRA
W0 + B A with B0 = 0, A trained, step = polar factor directions on EMA momentum (beta1), merged first-order step
rescaled to ||dB A + B dA||_F = S (the ladder variable), as `toy.py linear --opt frob`.
Label noise: isotropic (noise_rank = 0) or confined to a random noise_rank-dimensional output subspace with the same
total variance (noise_std^2 d), so the output-side noise participation ratio is D = noise_rank and SNR_W is unchanged.
batch "inf" = population gradient.

Readout per (batch, rank), at the optimum of the last-tenth mean loss: S_F*, S_x*, S_2* (power iteration, linalg.smax),
the step's stable rank S_F^2/S_2^2, and f = E||u - E u||^2 / E||u||^2 over n_probe draws of the momentum buffer
(EMA of population gradients plus its stationary noise from a fresh minibatch), averaged over probes in the second half. Exact quantities throughout: this
experiment checks whether the measures work, not how cheaply they can be estimated."""
import argparse
import json
import math
import os

import numpy as np
import torch

from lora_playground.toy.analysis import ladder_optimum, rank_exponent
from lora_playground.toy.linalg import polar, smax
from lora_playground.toy.population import linear_instance


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--batches", default="16,1024,inf"); p.add_argument("--ranks", default="4,8,16,32,64")
    p.add_argument("--noise_rank", type=int, default=0, help="0 = isotropic label noise; k > 0 = rank-k output noise")
    p.add_argument("--d", type=int, default=256); p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--S_min", type=float, default=1e-3); p.add_argument("--S_max", type=float, default=1e-1)
    p.add_argument("--n_S", type=int, default=25)
    p.add_argument("--xalpha", type=float, default=1.5); p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--dnorm", type=float, default=1.0)
    p.add_argument("--teacher_k", type=int, default=2); p.add_argument("--teacher_tail", type=float, default=0.0)
    p.add_argument("--noise_std", type=float, default=1.0); p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--n_probe", type=int, default=16, help="fresh minibatches per noise-fraction probe")
    p.add_argument("--probe_every", type=int, default=100)
    p.add_argument("--mN_probe", action="store_true",
                   help="also store per-S m = <g_bar, u_bar> and N = E<xi, u - u_bar> (sstar_rank_invariance.md eq. 0) "
                        "from the same resampled-buffer draws; off by default (outputs unchanged)")
    p.add_argument("--avg_probe", action="store_true",
                   help="also track an EMA (coefficient avg_beta) of the merged displacement BA, the mean-path stand-in of "
                        "sstar_rank_invariance.md; stores the tail loss there (tail_avg, so floor F = tail - tail_avg) and, "
                        "with --mN_probe, m_avg = <g_bar(W_avg), u_bar>")
    p.add_argument("--avg_beta", type=float, default=0.99)
    p.add_argument("--dir", choices=["polar", "sgd"], default="polar",
                   help="factor step direction before the Frobenius rescale: polar factor (PoLoRA-like) or the raw momentum "
                        "(normalized SGD on the factors, linear in the gradient)")
    p.add_argument("--mode_split", action="store_true",
                   help="with --drain_steps: per-Sigma_x-eigenmode-octave L_T, L_drain and N (floor law per curvature band)")
    p.add_argument("--drain_steps", type=int, default=0,
                   help=">0: after the run continue at S/10 for this many steps; store L_T, L_drain and m, N at the drained state")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    return p.parse_args(argv)


def run(rank, Ss, batch, a, dev):
    g = torch.Generator(device=dev).manual_seed(a.seed)
    rn = lambda *s: torch.randn(*s, generator=g, device=dev)
    inst = linear_instance(a, rn, dev); Dst, Sig, Lx, d = inst.Dst, inst.Sig, inst.Lx, a.d
    L = len(Ss); S = torch.tensor(Ss, device=dev, dtype=torch.float32).view(L, 1, 1)
    A = (rn(rank, d) / math.sqrt(d)).expand(L, rank, d).clone(); B = torch.zeros(L, d, rank, device=dev)
    gn = torch.Generator(device=dev).manual_seed(10_000 + a.seed)   # noise subspace: own stream, instance unchanged
    if a.noise_rank:
        Pn, _ = torch.linalg.qr(torch.randn(d, a.noise_rank, generator=gn, device=dev))
        noise = lambda b: a.noise_std * math.sqrt(d / a.noise_rank) * (Pn @ rn(a.noise_rank, b))
    else:
        noise = lambda b: a.noise_std * rn(d, b)
    exact = batch == "inf"; b = 16 if exact else int(batch)

    def pop_grads(A, B):
        ES = (B @ A - Dst) @ Sig
        return ES @ A.transpose(1, 2), B.transpose(1, 2) @ ES

    def grads(A, B, nb, want_W=False):
        if exact:
            ES = (B @ A - Dst) @ Sig
            return ES @ A.transpose(1, 2), B.transpose(1, 2) @ ES
        X = Lx @ rn(d, nb); R = (B @ A - Dst) @ X - noise(nb)
        if want_W:   # also the merged-weight minibatch gradient G = R X^T / nb (same draws, no extra RNG use)
            G = (R @ X.T) / nb
            return G @ A.transpose(1, 2), B.transpose(1, 2) @ G, G
        return (R @ (A @ X).transpose(1, 2)) / nb, (B.transpose(1, 2) @ R @ X.T) / nb

    def step(MB, MA, A, B, a_on, Sv=None):
        f = polar if a.dir == "polar" else (lambda M: M)       # "sgd": normalized SGD on the factors (App. C)
        dB = -f(MB); dA = -f(MA) if a_on else torch.zeros_like(A)
        c = (S if Sv is None else Sv).view(-1) / (torch.linalg.matrix_norm(dB @ A + B @ dA) + 1e-30)
        return c.view(-1, 1, 1) * dB, c.view(-1, 1, 1) * dA

    pop = inst.loss
    sums = {k: torch.zeros(L, device=dev, dtype=torch.float64) for k in ("SF", "Sx", "S2", "tail")}
    f_sum, f_n, tail_n, tail_from = torch.zeros(L, device=dev, dtype=torch.float64), 0, 0, a.steps - a.steps // 10
    mB = mA = pB = pA = None
    mN = {k: torch.zeros(L, device=dev, dtype=torch.float64) for k in ("m", "N", "g2", "xi2")} if a.mN_probe else None
    if mN is not None and a.avg_probe:
        mN["m_avg"] = torch.zeros(L, device=dev, dtype=torch.float64)
    Wavg = torch.zeros(L, d, d, device=dev) if a.avg_probe else None          # EMA of the merged displacement B A
    tail_avg = torch.zeros(L, device=dev, dtype=torch.float64)
    popW = lambda W: 0.5 * (((W - Dst) @ Sig) * (W - Dst)).sum((1, 2))
    cbuf = math.sqrt((1 - a.beta1) / (1 + a.beta1))   # stationary noise std of the EMA buffer per unit gradient noise
    for t in range(1, a.steps + 1):
        GB, GA = grads(A, B, b); QB, QA = pop_grads(A, B)
        mB = GB.clone() if t == 1 else a.beta1 * mB + (1 - a.beta1) * GB
        pB = QB.clone() if t == 1 else a.beta1 * pB + (1 - a.beta1) * QB      # EMA of population gradients
        if t > 1:
            mA = GA.clone() if t == 2 else a.beta1 * mA + (1 - a.beta1) * GA
            pA = QA.clone() if t == 2 else a.beta1 * pA + (1 - a.beta1) * QA
        if t > a.steps // 2 and t % a.probe_every == 0 and not exact:
            # noise fraction of the step with the momentum buffer resampled (sstar_rank_invariance.md App. D.1):
            # buffer_d = EMA of population gradients + cbuf (g_d - g_pop), g_d a fresh minibatch gradient
            Us, Gs = [], []
            for _ in range(a.n_probe):
                if a.mN_probe:
                    GBp, GAp, Gp = grads(A, B, b, want_W=True); Gs.append(Gp)
                else:
                    GBp, GAp = grads(A, B, b)
                dBp, dAp = step(pB + cbuf * (GBp - QB), pA + cbuf * (GAp - QA), A, B, True)
                Us.append(dBp @ A + B @ dAp)
            Us = torch.stack(Us); Ub = Us.mean(0)
            f_sum += ((Us - Ub).square().sum((2, 3)).mean(0) / Us.square().sum((2, 3)).mean(0)).double(); f_n += 1
            if a.mN_probe:
                # u = -U/S (descent direction per unit S); g_bar = population merged-weight gradient at the iterate;
                # xi_d = G_d - g_bar. With u_bar the sample mean over n draws, E[mean_d <xi_d, u_d - u_bar>] = (1-1/n) N
                # (u_bar contains u_d), so rescale by n/(n-1).
                gbar = (B @ A - Dst) @ Sig; Xi = torch.stack(Gs) - gbar
                u, ub = -Us / S, -Ub / S; n = a.n_probe
                mN["m"] += (gbar * ub).sum((1, 2)).double()
                mN["N"] += ((Xi * (u - ub)).sum((2, 3)).mean(0) * n / (n - 1)).double()
                mN["g2"] += gbar.square().sum((1, 2)).double()
                mN["xi2"] += Xi.square().sum((2, 3)).mean(0).double()
                if Wavg is not None:
                    mN["m_avg"] += (((Wavg - Dst) @ Sig) * ub).sum((1, 2)).double()
        dB, dA = step(mB, mA, A, B, t > 1)
        U = dB @ A + B @ dA
        sums["SF"] += torch.linalg.matrix_norm(U).double()
        sums["Sx"] += ((U @ Sig) * U).sum((1, 2)).clamp_min(0).sqrt().double()
        sums["S2"] += smax(U).double()
        A, B = A + dA, B + dB
        if Wavg is not None:
            Wavg = B @ A if t == 1 else a.avg_beta * Wavg + (1 - a.avg_beta) * (B @ A)
        if t > tail_from:
            sums["tail"] += pop(A, B).double(); tail_n += 1
            if Wavg is not None:
                tail_avg += popW(Wavg).double()
    out = {k: (v / (tail_n if k == "tail" else a.steps)).tolist() for k, v in sums.items()}
    out["f"] = (f_sum / f_n).tolist() if f_n else [0.0] * L
    if mN is not None and f_n:
        out.update({k: (v / f_n).tolist() for k, v in mN.items()})
    if Wavg is not None:
        out["tail_avg"] = (tail_avg / tail_n).tolist()
    if a.drain_steps and not exact:
        # drained weights (sstar_rank_invariance.md Part II): continue at S/10 through the same step map and momentum;
        # L_drain = loss there, floor F = L(T) - L_drain. Then, at the drained state and with the step size S of the run,
        # m and N from n_probe resampled-buffer draws (pB, pA re-accumulated during the drain).
        L_T = pop(A, B).double()
        if a.mode_split:
            # Sigma_x eigenmodes q_j (eigenvalue lam_j), binned by index octave; the population loss splits exactly as
            # sum_j 1/2 lam_j ||E q_j||^2, so per-bin floor = per-bin L_T - per-bin L_drain
            jj = torch.arange(1, d + 1, device=dev); mb = torch.floor(torch.log2(jj.float())).long(); nb = int(mb.max()) + 1
            oh = torch.zeros(d, nb, device=dev); oh[torch.arange(d, device=dev), mb] = 1.0
            Qx, lamx = inst.Qx, inst.lam
            bin_loss = lambda A, B: (0.5 * lamx * ((B @ A - Dst) @ Qx).square().sum(1)) @ oh
            LT_bins = bin_loss(A, B)
        for _ in range(a.drain_steps):
            GB, GA = grads(A, B, b); QB, QA = pop_grads(A, B)
            mB = a.beta1 * mB + (1 - a.beta1) * GB; mA = a.beta1 * mA + (1 - a.beta1) * GA
            pB = a.beta1 * pB + (1 - a.beta1) * QB; pA = a.beta1 * pA + (1 - a.beta1) * QA
            dB, dA = step(mB, mA, A, B, True, Sv=0.1 * S)
            A, B = A + dA, B + dB
        out["L_T"] = L_T.tolist(); out["L_drain"] = pop(A, B).double().tolist()
        Us, Gs = [], []
        QB, QA = pop_grads(A, B)
        for _ in range(a.n_probe):
            GBp, GAp, Gp = grads(A, B, b, want_W=True); Gs.append(Gp)
            dBp, dAp = step(pB + cbuf * (GBp - QB), pA + cbuf * (GAp - QA), A, B, True)
            Us.append(dBp @ A + B @ dAp)
        Us = torch.stack(Us); gbar = (B @ A - Dst) @ Sig; Xi = torch.stack(Gs) - gbar
        u, ub = -Us / S, -Us.mean(0) / S; n = a.n_probe
        out["m_drain"] = (gbar * ub).sum((1, 2)).double().tolist()
        out["N_drain"] = ((Xi * (u - ub)).sum((2, 3)).mean(0) * n / (n - 1)).double().tolist()
        if a.mode_split:
            # N split over input eigenmodes: <xi, u - ub> = sum_j <xi q_j, (u - ub) q_j>
            Nj = ((Xi @ Qx) * ((u - ub) @ Qx)).sum(2).mean(0) * n / (n - 1)               # L x d
            out["mode_bins"] = {"lam_bin": ((lamx @ oh) / oh.sum(0)).tolist(), "n_bin": oh.sum(0).tolist(),
                                "LT": LT_bins.double().tolist(), "Ldrain": bin_loss(A, B).double().tolist(),
                                "N": (Nj @ oh).double().tolist()}
    return out


def main(argv=None):
    a = parse(argv); ranks = [int(r) for r in a.ranks.split(",")]
    Ss = list(np.exp(np.linspace(np.log(a.S_min), np.log(a.S_max), a.n_S)))
    # probe flags off: args dict as before those flags existed
    args = {k: v for k, v in vars(a).items()
            if not ((k in ("mN_probe", "avg_probe", "drain_steps", "mode_split") and not v) or (k == "avg_beta" and not a.avg_probe)
                    or (k == "dir" and v == "polar"))}
    res = {"args": args, "S_grid": Ss, "batches": {}}
    for bs in a.batches.split(","):
        rows = {}
        for r in ranks:
            v = run(r, Ss, bs, a, a.device)
            o = ladder_optimum(v["SF"], v["tail"], {"Sx_star": v["Sx"], "S2_star": v["S2"]})
            o["SF_star"] = o.pop("x_star")
            o["f_at_opt"] = v["f"][o["i"]]                       # f at the grid optimum (0 when exact)
            o["srank_star"] = (o["SF_star"] / o["S2_star"]) ** 2
            o["Smix_star"] = math.exp(o["f_at_opt"] * math.log(o["SF_star"]) + (1 - o["f_at_opt"]) * math.log(o["Sx_star"]))
            rows[r] = {**o, "per_S": v}
        ex = {k: rank_exponent(ranks, [rows[r][k] for r in ranks])
              for k in ("SF_star", "Sx_star", "S2_star", "Smix_star", "srank_star")}
        res["batches"][bs] = {"rows": rows, "exponents": ex}
        fs = " ".join(f"{rows[r]['f_at_opt']:.2f}" for r in ranks)
        edges = sum(rows[r]["edge"] for r in ranks)
        print(f"k={a.noise_rank} batch {bs}: e(S_F) {ex['SF_star']:+.3f} e(S_x) {ex['Sx_star']:+.3f} "
              f"e(S_2) {ex['S2_star']:+.3f} e(S_mix) {ex['Smix_star']:+.3f} e(srank) {ex['srank_star']:+.3f} "
              f"f@opt [{fs}] edges {edges}", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(res, open(a.out, "w"))
