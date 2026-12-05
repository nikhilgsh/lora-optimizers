"""Toy landscape for the rank-invariance of the best merged step size (ported from scripts/toy/rank_landscape_toy.py;
same flags -> same instance and trajectory as that script).

One d x d weight W = B A (B: d x r, A: r x d; B starts at 0, A Gaussian), trained on a quadratic loss with
Kronecker curvature and matched noise:

    L(W)   = 1/2 tr( (W - W*) Sx (W - W*)^T So )           curvature operator H = Sx (x) So
    G_t    = So (W - W*) Sx + sigma So^{1/2} Z_t Sx^{1/2}    Z_t iid N(0, 1): noise covariance sigma^2 H

    Sx, So have eigenvalues i^{-alpha} (a few large curvatures and a long tail); W* has rank m (the mean gradient at
    W = 0 is low rank).

Optimizer (a stand-in for PoLoRA with the merged step held fixed): EMA momentum of the factor gradients B^T G and
G A^T, a polar step on each (all singular values of the factor step equal), then one rescaling so that the merged
step B dA + dB A has Frobenius norm S.

For every rank and a grid of S the script runs an ensemble and records, along the run,
    loss     noise-free loss L(W_t)
    R        full-space ratio ||Gbar(W_t)||^2 / tr C,   tr C = sigma^2 tr Sx tr So
    q        ratio through the factors (||B^T Gbar||^2 + ||Gbar A^T||^2) / E(noise energy through the factors)
    q_rand   the same through Gaussian factors of the same per-factor Frobenius norms  (selectivity s = q / q_rand)
and the best S per rank from a quadratic fit of the final loss in log S.

Usage: python scripts/toy/toy.py landscape --d 512 --ranks 4,8,16,32,64,128 --out results/toy/rank_landscape/d512.json
"""
import argparse
import json
import math
import time

import numpy as np
import torch


def polar(M):
    """U V^T of the thin SVD, batched, over every singular direction. Unlike linalg.polar_svd it does not zero the
    null directions, so polar(0) is a nonzero orthogonal matrix: at t = 1 (B = 0, m_A = 0) dA is nonzero and moves A.
    Kept as is to preserve the trajectory of the original script."""
    U, _, Vh = torch.linalg.svd(M, full_matrices=False)
    return U @ Vh


def polar_gram(M):
    """The same polar factor for full-rank M from its small-side Gram: X (X^T X)^-1/2 with the r x r eigendecomposition
    in float64 on the CPU. The batched CUDA SVD in polar() costs 29 ms (r = 4) to 180 ms (r = 64) per call at the
    default ensemble; this costs ~1 ms. Used from step 2 on, where the momenta have full rank; step 1 (m_A = 0, whose
    polar is the SVD's arbitrary orthogonal completion) keeps polar(). Outputs match polar() runs to ~3e-6 relative
    (float32 rounding of a different exact method; landscape run at T = 500)."""
    wide = M.shape[-2] <= M.shape[-1]
    X = (M if wide else M.transpose(-1, -2)).double()
    e, Q = torch.linalg.eigh((X @ X.transpose(-1, -2)).cpu())
    e, Q = e.to(M.device), Q.to(M.device)
    P = (((Q * e.clamp_min(1e-300).rsqrt().unsqueeze(-2)) @ Q.transpose(-1, -2)) @ X).to(M.dtype)
    return P if wide else P.transpose(-1, -2)


def run_rank(r, a, dev):
    d, T = a.d, a.T
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    lam = torch.arange(1, d + 1, device=dev, dtype=torch.float32) ** (-a.alpha)
    sx, so = lam, lam if a.out_spectrum else torch.ones(d, device=dev)       # work in the eigenbases of Sx and So
    Wstar = torch.zeros(d, d, device=dev)
    mw = d if a.wstar_alpha > 0 else a.m       # full-rank target with singular values i^-wstar_alpha, else rank m, flat
    Um = torch.linalg.qr(torch.randn(d, mw, device=dev, generator=gen))[0]
    Vm = torch.linalg.qr(torch.randn(d, mw, device=dev, generator=gen))[0]
    sw = torch.arange(1, mw + 1, device=dev, dtype=torch.float32) ** (-a.wstar_alpha) if a.wstar_alpha > 0 else torch.ones(mw, device=dev)
    Wstar = a.wstar_scale * (Um * sw[None, :]) @ Vm.T
    g0 = (so[:, None] * Wstar * sx[None, :]).square().sum()
    if a.R0 > 0:                                 # choose sigma so that ||Gbar(0)||^2 / tr C = R0
        a.sigma = float((g0 / (a.R0 * sx.sum() * so.sum())).sqrt())
    trC = a.sigma ** 2 * sx.sum() * so.sum()
    S = torch.tensor(a.S_grid, device=dev).repeat_interleave(a.ens)           # (n,)
    n = S.numel()
    A = torch.randn(n, r, d, device=dev, generator=gen) / math.sqrt(d)
    B = torch.zeros(n, d, r, device=dev)
    mA = torch.zeros_like(A); mB = torch.zeros_like(B)
    rec_steps = sorted(set([int(x) for x in np.unique(np.round(np.logspace(1, math.log10(T), 24)))] + [T]))
    rec = {k: [] for k in ("step", "loss", "R", "q", "q_rand", "kappa", "gain_pred0", "gain_pred1")}
    # linear response of a noise-dominated polar step (predicted gain from B, A and the spectra only):
    #   dA ~ -(N N^T)^{-1/2} B^T Gbar (I - Px),  N N^T ~ sigma^2 cb^2 nx B^T So B;   dB likewise with K = A Sx A^T.
    #   pred0: small-rank limit, nx = tr Sx, Px = 0.   pred1: nx = r kx, Px = Sx / (Sx + kx), sum_i sx_i / (sx_i + kx) = r.
    cb = math.sqrt((1 - a.beta1) / (1 + a.beta1))
    def kap(l):
        lo, hi = torch.tensor(1e-12, device=dev), l.sum()
        for _ in range(100):
            mid = (lo * hi).sqrt()
            if (l / (l + mid)).sum() > r: lo = mid
            else: hi = mid
        return (lo * hi).sqrt()
    kx, ko = (kap(sx), kap(so)) if r < d else (torch.tensor(0., device=dev),) * 2
    def inv_quarter(M):
        e, V = torch.linalg.eigh(M)
        e = e.clamp_min(1e-10 * e.amax(-1, keepdim=True).clamp_min(1e-30))
        return (V * e.pow(-0.25)[:, None, :]) @ V.transpose(1, 2)
    # exact per-step budget of the quadratic loss: L(W + U) - L(W) = <Gbar, U> + 1/2 <U, H U>.  Window means of
    #   gain = -<Gbar, U> / S   (first-order decrease per unit step length; gain_A, gain_B: the B dA and dB A parts)
    #   curv = <U, H U> / S^2   (curvature along the step)
    #   nA, nB = ||A||_F^2, ||B||_F^2;  rho = the rescaling applied to the polar factor steps
    #   top = the n_top entries (i, j) of largest curvature so_i sx_j.  e_top, g_top: fraction of ||U||^2 and of
    #   ||Gbar||^2 in top; gain_top, curv_top: the parts of gain and curv from top (both split exactly, H is diagonal)
    bud_keys = ("gain", "gain_A", "gain_B", "curv", "nA", "nB", "rho", "e_top", "g_top", "gain_top", "curv_top")
    h = so[:, None] * sx[None, :]
    top = (h >= h.flatten().topk(a.n_top).values[-1]).float()[None]
    for k in bud_keys:
        rec[k] = []
    bud = {k: torch.zeros(n, device=dev) for k in bud_keys}; n_bud = 0
    tail = torch.zeros(n, device=dev); n_tail = 0
    # running average of the factors (as the trainer's weight EMA: A and B separately, bias-corrected);
    # loss_avg = L(B_avg A_avg) is the loss at averaged weights, loss - loss_avg the floor
    eA = torch.zeros_like(A); eB = torch.zeros_like(B); tail_avg = torch.zeros(n, device=dev)

    def mean_grad(W):
        return so[None, :, None] * (W - Wstar) * sx[None, None, :]

    for t in range(1, T + 1):
        W = B @ A
        Gbar = mean_grad(W)
        Z = torch.randn(n, d, d, device=dev, generator=gen)
        G = Gbar + a.sigma * so.sqrt()[None, :, None] * Z * sx.sqrt()[None, None, :]
        gA = B.transpose(1, 2) @ G; gB = G @ A.transpose(1, 2)
        mA.mul_(a.beta1).add_(gA, alpha=1 - a.beta1); mB.mul_(a.beta1).add_(gB, alpha=1 - a.beta1)
        pf = polar_gram if a.polar_gram and t > 1 else polar
        dA = -pf(mA); dB = -pf(mB)
        U = B @ dA + dB @ A
        scale = S / U.flatten(1).norm(dim=1).clamp_min(1e-30)
        UA = B @ dA; UB = dB @ A
        bud["gain_A"] -= (Gbar * UA).flatten(1).sum(1) * scale / S; bud["gain_B"] -= (Gbar * UB).flatten(1).sum(1) * scale / S
        bud["gain"] -= (Gbar * U).flatten(1).sum(1) * scale / S
        bud["curv"] += (U * (so[None, :, None] * U * sx[None, None, :])).flatten(1).sum(1) * (scale / S) ** 2
        Un = U * (scale / S)[:, None, None]
        bud["e_top"] += (Un.square() * top).flatten(1).sum(1); bud["g_top"] += (Gbar.square() * top).flatten(1).sum(1) / Gbar.flatten(1).square().sum(1)
        bud["gain_top"] -= (Gbar * Un * top).flatten(1).sum(1); bud["curv_top"] += (Un.square() * h[None] * top).flatten(1).sum(1)
        bud["nA"] += A.flatten(1).square().sum(1); bud["nB"] += B.flatten(1).square().sum(1); bud["rho"] += scale; n_bud += 1
        A.add_(scale[:, None, None] * dA); B.add_(scale[:, None, None] * dB)
        eA.mul_(a.ema).add_(A, alpha=1 - a.ema); eB.mul_(a.ema).add_(B, alpha=1 - a.ema)
        if t > T - a.tail:
            tail += 0.5 * ((B @ A - Wstar) * mean_grad(B @ A)).flatten(1).sum(1); n_tail += 1
            Wa = (eB @ eA) / (1 - a.ema ** t) ** 2
            tail_avg += 0.5 * ((Wa - Wstar) * mean_grad(Wa)).flatten(1).sum(1)
        if t in rec_steps:
            W = B @ A; Gb = mean_grad(W)
            loss = 0.5 * ((W - Wstar) * Gb).flatten(1).sum(1)
            R = Gb.flatten(1).square().sum(1) / trC
            # through the factors: signal and expected noise energy (noise covariance sigma^2 Sx (x) So)
            sig = (B.transpose(1, 2) @ Gb).flatten(1).square().sum(1) + (Gb @ A.transpose(1, 2)).flatten(1).square().sum(1)
            noi = a.sigma ** 2 * ((B.square() * so[None, :, None]).flatten(1).sum(1) * sx.sum()
                                  + (A.square() * sx[None, None, :]).flatten(1).sum(1) * so.sum())
            # Gaussian factors with the same Frobenius norms see ||Gbar||^2 (|B|^2 + |A|^2)/d and tr C (|B|^2 + |A|^2)/d
            q_rand = R
            # kappa = tr(PC) / sqrt(tr C tr(P^2 C)), P[N] = B B^T N + N A^T A, C = sigma^2 Sx (x) So
            bsb = (B.square() * so[None, :, None]).flatten(1).sum(1); asa = (A.square() * sx[None, None, :]).flatten(1).sum(1)
            BtSB = B.transpose(1, 2) @ (so[None, :, None] * B); ASAt = (A * sx[None, None, :]) @ A.transpose(1, 2)
            p2c = a.sigma ** 2 * (((B.transpose(1, 2) @ B) * BtSB).flatten(1).sum(1) * sx.sum()
                                  + so.sum() * ((A @ A.transpose(1, 2)) * ASAt).flatten(1).sum(1) + 2 * bsb * asa)
            kappa = noi / (trC * p2c).sqrt()
            XA = inv_quarter(BtSB) @ (B.transpose(1, 2) @ Gb); XB = (Gb @ A.transpose(1, 2)) @ inv_quarter(ASAt)
            den = a.sigma * cb * (A.flatten(1).square().sum(1) + B.flatten(1).square().sum(1)).sqrt()
            gp0 = (XA.flatten(1).square().sum(1) / sx.sum().sqrt() + XB.flatten(1).square().sum(1) / so.sum().sqrt()) / den
            gp1 = ((XA.square() * (kx / (sx + kx))[None, None, :]).flatten(1).sum(1) / (r * kx).sqrt()
                   + (XB.square() * (ko / (so + ko))[None, :, None]).flatten(1).sum(1) / (r * ko).sqrt()) / den
            rec["step"].append(t)
            for k in bud_keys:
                rec[k].append((bud[k] / n_bud).view(len(a.S_grid), a.ens).mean(1).tolist()); bud[k].zero_()
            n_bud = 0
            for k, v in (("loss", loss), ("R", R), ("q", sig / noi), ("q_rand", q_rand), ("kappa", kappa), ("gain_pred0", gp0), ("gain_pred1", gp1)):
                rec[k].append(v.view(len(a.S_grid), a.ens).mean(1).tolist())
    final = (tail / n_tail).view(len(a.S_grid), a.ens)
    L = final.mean(1).cpu().numpy(); Lse = (final.std(1) / math.sqrt(a.ens)).cpu().numpy()
    ls = np.log(np.array(a.S_grid))
    i = int(L.argmin())
    lo, hi = max(i - 2, 0), min(i + 3, len(ls))
    c = np.polyfit(ls[lo:hi], L[lo:hi], 2)
    s_star = float(np.exp(np.clip(-c[1] / (2 * c[0]), ls[0], ls[-1]))) if c[0] > 0 else float(np.exp(ls[i]))
    favg = (tail_avg / n_tail).view(len(a.S_grid), a.ens).mean(1).tolist()
    return dict(rank=r, final_loss_avg=favg, final_loss=L.tolist(), final_loss_se=Lse.tolist(), S_star=s_star, S_star_grid=float(a.S_grid[i]),
                edge=bool(i in (0, len(ls) - 1)), trace=rec)


def add_args(ap):
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--ranks", default="4,8,16,32,64,128")
    ap.add_argument("--m", type=int, default=8, help="rank of W* (number of strong directions of the mean gradient)")
    ap.add_argument("--alpha", type=float, default=1.0, help="curvature eigenvalues i^-alpha")
    ap.add_argument("--out_spectrum", action=argparse.BooleanOptionalAction, default=True,
                    help="output-side curvature with the same spectrum as the input side (else identity)")
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--R0", type=float, default=1.5,
                    help="if > 0, set sigma so that the full-space ratio at W = 0 equals this (overrides --sigma)")
    ap.add_argument("--wstar_alpha", type=float, default=0.0,
                    help="if > 0, W* is full rank with singular values i^-wstar_alpha (higher rank then reaches lower loss)")
    ap.add_argument("--wstar_scale", type=float, default=1.0)
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--tail", type=int, default=100, help="final loss = mean over the last this many steps")
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--ens", type=int, default=8)
    ap.add_argument("--S_min", type=float, default=3e-4)
    ap.add_argument("--S_max", type=float, default=1e-1)
    ap.add_argument("--n_S", type=int, default=11)
    ap.add_argument("--ema", type=float, default=0.99, help="coefficient of the running average of the factors")
    ap.add_argument("--n_top", type=int, default=256, help="size of the high-curvature entry set for the *_top traces")
    ap.add_argument("--polar_gram", action="store_true",
                    help="polar step from the float64 r x r Gram eigendecomposition (polar_gram) instead of the batched "
                         "CUDA SVD: 4-20x faster at r <= 16, outputs differ at float32 rounding (up to 5e-5 on final_loss_se); "
                         "for r < d only (at r = d = 128 the inv_quarter diagnostic's eigh failed to converge)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    return ap


def parse(argv=None):
    a = add_args(argparse.ArgumentParser()).parse_args(argv)
    a.S_grid = np.exp(np.linspace(math.log(a.S_min), math.log(a.S_max), a.n_S)).tolist()
    return a


def main(argv=None):
    a = parse(argv)
    dev = torch.device(a.device)
    res = dict(args={k: v for k, v in vars(a).items()}, ranks=[])
    for r in [int(x) for x in a.ranks.split(",")]:
        t0 = time.time()
        out = run_rank(r, a, dev)
        res["ranks"].append(out)
        print(f"d {a.d} r {r:4d}: S* {out['S_star']:.5f} (grid {out['S_star_grid']:.5f}{', at grid edge' if out['edge'] else ''})  "
              f"best loss {min(out['final_loss']):.5f}  ({time.time() - t0:.0f}s)", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print(f"RANK_TOY_OK {a.out}", flush=True)


if __name__ == "__main__":
    main()
