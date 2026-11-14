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

    def grads(A, B, nb):
        if exact:
            ES = (B @ A - Dst) @ Sig
            return ES @ A.transpose(1, 2), B.transpose(1, 2) @ ES
        X = Lx @ rn(d, nb); R = (B @ A - Dst) @ X - noise(nb)
        return (R @ (A @ X).transpose(1, 2)) / nb, (B.transpose(1, 2) @ R @ X.T) / nb

    def step(MB, MA, A, B, a_on):
        dB = -polar(MB); dA = -polar(MA) if a_on else torch.zeros_like(A)
        c = S.view(-1) / (torch.linalg.matrix_norm(dB @ A + B @ dA) + 1e-30)
        return c.view(-1, 1, 1) * dB, c.view(-1, 1, 1) * dA

    pop = inst.loss
    sums = {k: torch.zeros(L, device=dev, dtype=torch.float64) for k in ("SF", "Sx", "S2", "tail")}
    f_sum, f_n, tail_n, tail_from = torch.zeros(L, device=dev, dtype=torch.float64), 0, 0, a.steps - a.steps // 10
    mB = mA = pB = pA = None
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
            Us = []
            for _ in range(a.n_probe):
                GBp, GAp = grads(A, B, b)
                dBp, dAp = step(pB + cbuf * (GBp - QB), pA + cbuf * (GAp - QA), A, B, True)
                Us.append(dBp @ A + B @ dAp)
            Us = torch.stack(Us); Ub = Us.mean(0)
            f_sum += ((Us - Ub).square().sum((2, 3)).mean(0) / Us.square().sum((2, 3)).mean(0)).double(); f_n += 1
        dB, dA = step(mB, mA, A, B, t > 1)
        U = dB @ A + B @ dA
        sums["SF"] += torch.linalg.matrix_norm(U).double()
        sums["Sx"] += ((U @ Sig) * U).sum((1, 2)).clamp_min(0).sqrt().double()
        sums["S2"] += smax(U).double()
        A, B = A + dA, B + dB
        if t > tail_from:
            sums["tail"] += pop(A, B).double(); tail_n += 1
    out = {k: (v / (tail_n if k == "tail" else a.steps)).tolist() for k, v in sums.items()}
    out["f"] = (f_sum / f_n).tolist() if f_n else [0.0] * L
    return out


def main(argv=None):
    a = parse(argv); ranks = [int(r) for r in a.ranks.split(",")]
    Ss = list(np.exp(np.linspace(np.log(a.S_min), np.log(a.S_max), a.n_S)))
    res = {"args": vars(a), "S_grid": Ss, "batches": {}}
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
