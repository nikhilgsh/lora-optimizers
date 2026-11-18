"""Anytime SNR-gated preconditioner in the linearized-polar toy (setup of scripts/diag/toy_short_horizon.py).

Theory (previews/linearized_polar_nqm.md section 8b; scripts/diag/toy_permode_model.py): per mode, loss
l_i = b_i exp(-u_i) + n_i G(u_i), b_i = 1/2 lam_i z0^2, n_i = c0/(2 lam_i N), u_i = lam_i sum_t eta_t k_i, with
optimal progress u_i*(N) ~ ln(lam_i^2 z0^2 N / c0). Anytime rule: once mode i's gate lam_i^2 z0^2 N(t)/c0 >= e is
open, per-step contraction eta_t k_i lam_i = c/(t + t0) (Newton gains, 1/t decay); before that, no step on mode i.

Two parts:
  permode : offline per-mode model (no momentum, exact discrete recursion, per-mode gains free): best fixed p with
            linear decay (Frobenius-normalised gains, as toy_permode_model.py), per-mode-optimal u with the linear-decay
            shape (the offline oracle of that family), the closed-form u* rule, and the gated 1/t rule (global c, t0).
  real    : the real toy optimizer (L msign(L q R) R, Frobenius-normalised to sqrt(r), momentum mu, Nesterov om = mu).
            Linear-decay arms: fixed p in {0, 1/4, 1/2}; p rising 0 -> 1/2 linearly; logistic 0 -> 1/2 at T/2 (width
            0.1 T). Anytime arms use the p = 1/2 conditioners, eta_t = eta * t0/(t + t0) (t0 = 10, no knowledge of T), and
            a per-mode gate applied to the step in the KNOWN eigenbasis: D' = U_r (mask * (U_r^T D U_d)) U_d^T (no
            re-normalisation, so open modes keep the p = 1/2 gains). Gate: 'orc' uses the known lam, z0^2 = 1, c0 = 1
            (lam^2 B t >= e); 'onl' estimates per mode, per seed, the mean-gradient energy and the per-example noise from
            EMAs (beta = 0.99) of the gradient in the eigenbasis, debiased for the EMA's own noise, and latches open
            when sig2 * t / var_mb >= e. 'onl' therefore knows the basis and curvature (through the conditioners) and
            estimates only the SNR.
            Paired noise: same generator seeds and draw shapes as toy_short_horizon / toy_anneal, so the fixed-p arms
            reproduce results/toy_short_horizon/map.json exactly at mu = 0.9.

    python scripts/diag/toy_anytime.py --part real --T 1024 --mu 0.9        # one worker
    python scripts/diag/toy_anytime.py --part permode
    python scripts/diag/toy_anytime.py --part summary
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling diag scripts, not an installed package
from toy_short_horizon import setup, direction_fast, tuned, DT, NBIN   # noqa: E402

OUT = "results/toy_anytime"
BS = (8, 128, 512)
TS = (256, 1024, 4096, 16384)
LIN_ARMS = ("p0", "p0.25", "p0.5", "rise", "logistic")
ANY_ARMS = ("any_orc", "any_onl")
ARMS = LIN_ARMS + ANY_ARMS
T0 = 10.0
GATE = math.e
ETAS_LIN = torch.logspace(-2.75, -0.25, 16, dtype=DT)     # = the grid of map.json
ETAS_ANY = torch.logspace(-2.5, 1.25, 16, dtype=DT)
A_CRIT = {0.9: 2*(1 + 0.9)/(1 + 0.9 - 2*0.9*0.9), 0.0: 2.0}


def p_of_t(arm, t, T):
    if arm.startswith("p0"):
        return float(arm[1:])
    if arm == "rise":
        return 0.5*t/T
    if arm == "logistic":
        return 0.5/(1 + math.exp(-(t - 0.5*T)/(0.1*T)))
    return 0.5                                                # anytime arms: Newton gains


def run_real(pb, T, mu, S, c0, gen, nrec=64):
    A, nB, E = len(ARMS), len(BS), len(ETAS_LIN)
    om = mu
    shape = (A, nB, E, S) + tuple(pb["W0"].shape)
    W = pb["W0"].expand(shape).clone()
    m = torch.zeros_like(W)
    Ur, Ud, lam = pb["Ur"], pb["Ud"], pb["lam"]                 # lam (nb, r, d) in eigen coords
    lr_ = torch.linalg.eigvalsh(pb["Gr"])
    ld = torch.linalg.eigvalsh(pb["Gd"])
    Bt = torch.tensor(BS, dtype=DT).reshape(1, nB, 1, 1, 1, 1, 1)
    Bv = torch.tensor(BS, dtype=DT).reshape(nB, 1, 1, 1, 1, 1)
    et = torch.stack([ETAS_LIN if a in LIN_ARMS else ETAS_ANY for a in ARMS]).reshape(A, 1, E, 1, 1, 1, 1)
    lin = torch.tensor([a in LIN_ARMS for a in ARMS]).reshape(A, 1, 1, 1, 1, 1, 1)
    i_orc, i_onl = ARMS.index("any_orc"), ARMS.index("any_onl")
    # online SNR state for the 'onl' arm, in eigen coords
    gm = torch.zeros((nB, E, S) + tuple(pb["W0"].shape), dtype=DT)
    gs = torch.zeros_like(gm)
    latch = torch.zeros_like(gm, dtype=torch.bool)
    beta = 0.99
    u_real = torch.zeros((A, nB, E) + tuple(lam.shape), dtype=DT)   # realised progress sum eta_t k lam (mean over seeds)
    amax = []                                                    # (t, max_mode eta_t k lam) per (A,nB,E)
    rec_every = max(1, T//nrec)
    k_prev, t_prev = None, 0
    for t in range(T):
        ps = torch.tensor([p_of_t(a, t, T) for a in ARMS], dtype=DT).reshape(A, 1, 1)
        L = ((Ur[None]*lr_[None, :, None, :]**(-ps[..., None])) @ Ur.mT[None])[:, None, None, None]
        R = ((Ud[None]*ld[None, :, None, :]**(-ps[..., None])) @ Ud.mT[None])[:, None, None, None]
        Z = torch.randn((1, 1, 1, S) + tuple(pb["W0"].shape), generator=gen, dtype=DT)
        g = pb["Gr"] @ W @ pb["Gd"] + torch.sqrt(c0/Bt)*Z
        m = mu*m + (1 - mu)*g
        q = om*m + (1 - om)*g
        D = direction_fast(q, L, R, pb["r"])
        # gates for the anytime arms (in eigen coords)
        mask = torch.ones(shape, dtype=DT)
        mask[i_orc] = (lam.pow(2)*Bv*max(t, 1) >= GATE).to(DT)
        ge = Ur.mT @ g[i_onl] @ Ud
        gm = beta*gm + (1 - beta)*ge
        gs = beta*gs + (1 - beta)*ge.pow(2)
        bc = 1 - beta**(t + 1)
        mean, sec = gm/bc, gs/bc
        var = (sec - mean.pow(2)).clamp_min(1e-30)
        w2 = (1 - beta)**2*(1 - beta**(2*(t + 1)))/((1 - beta**2)*bc**2)    # sum of squared normalised EMA weights
        sig2 = mean.pow(2) - var*w2
        latch = latch | ((sig2*max(t, 1)/var >= GATE) & (t >= 10))
        mask[i_onl] = latch.to(DT)
        De = Ur.mT @ D @ Ud
        D = torch.where(lin, D, Ur @ (mask*De) @ Ud.mT)
        f = torch.where(lin, torch.full((1,), 1 - t/T, dtype=DT), torch.full((1,), T0/(t + T0), dtype=DT))
        if t % rec_every == 0 or t == T - 1:
            qe = Ur.mT @ q @ Ud
            Dp = Ur.mT @ D @ Ud
            k = (Dp*qe).sum(3)/qe.pow(2).sum(3).clamp_min(1e-30)          # (A,nB,E,nb,r,d) per-mode gain on q
            a_eff = et[:, :, :, 0]*f[:, :, :, 0]*k*lam
            amax.append(dict(t=t, amax=a_eff.flatten(-3).amax(-1).tolist()))
            if k_prev is not None:
                u_real += a_eff_prev*(t - t_prev)
            a_eff_prev, k_prev, t_prev = a_eff, k, t
        W = W - et*f*D
    u_real += a_eff_prev*(T - t_prev)
    z = Ur.mT @ W @ Ud
    loss = (0.5*lam*z.pow(2)).sum((-3, -2, -1)).mean(-1)                     # (A,nB,E)
    mean, var = z.mean(3), z.var(3, unbiased=True)
    bins = pb["bins"]

    def binsum(x):
        flat = x.flatten(-3)
        out = torch.zeros(flat.shape[:-1] + (NBIN,), dtype=x.dtype)
        return out.scatter_add_(-1, bins.flatten().expand_as(flat), flat)

    def binmean(x):
        return binsum(x)/binsum(torch.ones_like(x))

    return dict(loss=loss, bias=binsum(0.5*lam*(mean.pow(2) - var/S)), fluct=binsum(0.5*lam*var),
                u_real=binmean(u_real), amax=amax, gate_open=binmean(mask[i_onl].mean(2)),
                gate_orc=binmean(mask[i_orc][:, 0, 0]))


def part_real(a):
    torch.set_num_threads(a.threads)
    pb = setup(4, 8, 32, 2)
    gen = torch.Generator().manual_seed(1000 + a.T)               # same noise stream as map / anneal runs
    t0 = time.time()
    o = run_real(pb, a.T, a.mu, a.S, 1.0, gen)
    rows = []
    for ai, arm in enumerate(ARMS):
        etas = ETAS_LIN if arm in LIN_ARMS else ETAS_ANY
        for bi, B in enumerate(BS):
            e, l, k, br = tuned(etas, o["loss"][ai, bi])
            amax0 = o["amax"][0]["amax"][ai][bi][k]
            amax_q = min(o["amax"], key=lambda r: abs(r["t"] - 0.25*a.T))["amax"][ai][bi][k]
            rows.append(dict(T=a.T, B=B, mu=a.mu, arm=arm, eta=e, eta_idx=k, loss=l, bracketed=br,
                             loss_curve=o["loss"][ai, bi].tolist(),
                             bias=o["bias"][ai, bi, k].tolist(), fluct=o["fluct"][ai, bi, k].tolist(),
                             u_real=o["u_real"][ai, bi, k].tolist(), amax_t0=amax0, amax_q25=amax_q,
                             a_crit=A_CRIT[a.mu]))
    rows.append(dict(T=a.T, mu=a.mu, kind="gates", bin_lam=pb["lam"].flatten()[pb["bins"].flatten() == 0].mean().item(),
                     gate_onl_final=o["gate_open"].tolist(), gate_orc_final=o["gate_orc"].tolist()))
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(rows=rows, sec=time.time() - t0), open(os.path.join(OUT, f"real_T{a.T}_mu{a.mu}.json"), "w"))
    print(f"T={a.T} mu={a.mu} done {time.time() - t0:.1f}s", flush=True)


# ------------------------------------------------------------------------------------------------ per-mode model
LAM = np.outer(np.logspace(0, -1, 8), 1.0/np.arange(1, 33)).ravel()
NBLOCK, Z02, C0 = 4, 1.0, 1.0


def permode_cell(B, T):
    t = np.arange(T, dtype=float)
    w = (1 - t/T)/(1 - t/T).sum()                                   # linear-decay shape, sum = 1
    lam = LAM[:, None]
    # (1) per-mode free u with linear decay: u grid
    ug = np.concatenate([[0.0], np.logspace(-2, 2.3, 87)])[None, :]
    zb = np.full((LAM.size, ug.size), Z02)
    v = np.zeros_like(zb)
    for s in range(T):
        a = np.minimum(ug*w[s], 2.0)
        zb *= (1 - a)**2
        v = (1 - a)**2*v + (a/lam)**2*C0/B
    Lu = 0.5*lam*(zb + v)                                           # (modes, u grid)
    free = NBLOCK*Lu.min(1).sum()
    # (2) closed-form u* rule with linear decay (pure, and with a tuned global multiplier on u*)
    ustar = np.maximum(0.0, np.log(LAM**2*Z02*B*T/C0))
    def lin_u(u):
        zb_, v_ = np.full(LAM.shape, Z02), np.zeros(LAM.shape)
        for s in range(T):
            a = np.minimum(u*w[s], 2.0)
            zb_ *= (1 - a)**2
            v_ = (1 - a)**2*v_ + (a/LAM)**2*C0/B
        return NBLOCK*(0.5*LAM*(zb_ + v_)).sum()
    closed = lin_u(ustar)
    closed_tuned = min(lin_u(c*ustar) for c in (0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0))
    # (3) gated 1/t rule: a_t = c/(t + t0) for t >= t_i, t_i = e c0/(lam^2 z0^2 B); tuned global c, t0
    ti = GATE*C0/(LAM**2*Z02*B)
    best_1t, best_par = np.inf, None
    for t0 in (1.0, 10.0, 100.0):
        cg = np.logspace(-1.5, 0.5, 21)[None, :]
        zb_ = np.full((LAM.size, cg.size), Z02)
        v_ = np.zeros_like(zb_)
        for s in range(T):
            a = np.minimum(np.where(s >= ti[:, None], cg/(s + t0), 0.0), 2.0)
            zb_ *= (1 - a)**2
            v_ = (1 - a)**2*v_ + (a/lam)**2*C0/B
        Lc = NBLOCK*(0.5*lam*(zb_ + v_)).sum(0)
        j = int(Lc.argmin())
        if Lc[j] < best_1t:
            best_1t, best_par = Lc[j], (float(cg[0, j]), t0, j in (0, cg.size - 1))
    # (4) per-mode-free 1/t start (oracle of the gated family, c = 1, t0 = 10): free start t_i per mode
    starts = np.unique(np.concatenate([[0], np.logspace(0, np.log10(T), 40).astype(int)]))
    zb_ = np.full((LAM.size, starts.size), Z02)
    v_ = np.zeros_like(zb_)
    cbest = best_par[0]
    for s in range(T):
        a = np.minimum(np.where(s >= starts[None, :], cbest/(s - starts[None, :] + 10.0), 0.0), 2.0)
        zb_ *= (1 - a)**2
        v_ = (1 - a)**2*v_ + (a/lam)**2*C0/B
    free_1t = NBLOCK*(0.5*lam*(zb_ + v_)).min(1).sum()
    # (5) best fixed p with linear decay and Frobenius-normalised gains (toy_permode_model)
    from toy_permode_model import tuned as pm_tuned
    fixed = {p: pm_tuned(lambda x, p=p: p, B, T)[0] for p in (0.0, 0.25, 0.5)}
    return dict(B=B, T=T, N=B*T, fixed=fixed, free_lin=free, closed=closed, closed_tuned=closed_tuned,
                gated_1t=best_1t, gated_1t_par=best_par, free_1t=free_1t)


def part_permode(a):
    rows = [permode_cell(B, T) for B in BS for T in TS]
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, "permode.json"), "w"))
    print("done permode")


# ------------------------------------------------------------------------------------------------ summary
def part_summary(a):
    lines = []
    pm = json.load(open(os.path.join(OUT, "permode.json")))
    lines.append("# 1. per-mode model (no momentum, per-mode gains free): loss relative to best fixed p (linear decay)")
    lines.append("B     T      N        bestfixed(p)      free-u(lin)  closed-u*  closed-u*tuned  gated-1/t(c,t0)      free-start-1/t")
    for r in pm:
        bp = min(r["fixed"], key=r["fixed"].get)
        bf = r["fixed"][bp]
        lines.append(f"{r['B']:<5} {r['T']:<6} {r['N']:<8} {bf:.4f} (p={bp})  "
                     f"{r['free_lin']/bf:.3f}        {r['closed']/bf:.3f}      {r['closed_tuned']/bf:.3f}           "
                     f"{r['gated_1t']/bf:.3f} (c={r['gated_1t_par'][0]:.3g},t0={r['gated_1t_par'][1]:g}"
                     f"{',edge' if r['gated_1t_par'][2] else ''})   {r['free_1t']/bf:.3f}")
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "real_T*_mu*.json"))):
        rows += [r for r in json.load(open(f))["rows"] if "arm" in r]
    for mu in sorted({r["mu"] for r in rows}, reverse=True):
        lines.append(f"\n# 2. real toy optimizer, mu = om = {mu}: R = L(arm)/L(p0); gap = L(arm)/L(best of {LIN_ARMS}) - 1;"
                     " * = lr at grid edge")
        lines.append("B     T      " + "  ".join(f"{x:>14}" for x in ARMS) + "   best-lin   gap_orc  gap_onl")
        for B in BS:
            for T in TS:
                cell = {r["arm"]: r for r in rows if r["mu"] == mu and r["B"] == B and r["T"] == T}
                if len(cell) < len(ARMS):
                    continue
                base = cell["p0"]["loss"]
                best = min(LIN_ARMS, key=lambda x: cell[x]["loss"])
                lb = cell[best]["loss"]
                lines.append(f"{B:<5} {T:<6} " + "  ".join(
                    f"{cell[x]['loss']/base:>13.3f}{'' if cell[x]['bracketed'] else '*'}" for x in ARMS)
                    + f"   {best:>8}   {cell['any_orc']['loss']/lb - 1:+.3f}   {cell['any_onl']['loss']/lb - 1:+.3f}")
        lines.append(f"\n# tuned eta of the anytime arms (anytime-ness: constant across T at fixed B?), mu = {mu}")
        for B in BS:
            for arm in ANY_ARMS:
                es = [next((r["eta"] for r in rows if r["mu"] == mu and r["B"] == B and r["T"] == T and r["arm"] == arm),
                           float("nan")) for T in TS]
                lines.append(f"B={B:<4} {arm:<8} " + "  ".join(f"T={T}:{e:.3g}" for T, e in zip(TS, es)))
        lines.append(f"\n# stability cap: max over modes of eta_t k lam at t=0 and t=T/4 for the tuned lr, vs a_crit, mu = {mu}")
        for B in BS:
            for T in TS:
                cell = {r["arm"]: r for r in rows if r["mu"] == mu and r["B"] == B and r["T"] == T}
                if not cell:
                    continue
                ac = next(iter(cell.values()))["a_crit"]
                lines.append(f"B={B:<4} T={T:<6} a_crit={ac:.2f} " + "  ".join(
                    f"{x}:{cell[x]['amax_t0']:.2g}/{cell[x]['amax_q25']:.2g}" for x in ARMS))
        for B, T in ((128, 1024), (8, 16384), (512, 4096)):
            cell = {r["arm"]: r for r in rows if r["mu"] == mu and r["B"] == B and r["T"] == T}
            if not cell:
                continue
            lam_bin = None
            lines.append(f"\n# realised progress u per curvature decile (0 = flattest) at tuned lr, B={B} T={T}, mu={mu};"
                         f" target u* = max(0, ln(lam^2 N)) per decile")
            pb = setup(4, 8, 32, 2)
            lam, bins = pb["lam"], pb["bins"]
            lam_bin = [lam.flatten()[bins.flatten() == k].mean().item() for k in range(NBIN)]
            ustar = [max(0.0, math.log(l*l*B*T)) for l in lam_bin]
            lines.append("u* target   " + " ".join(f"{u:6.2f}" for u in ustar))
            for x in ARMS:
                lines.append(f"{x:<10} " + " ".join(f"{u:6.2f}" for u in cell[x]["u_real"]))
            lines.append("bias       " + " | ".join(f"{x}:{sum(cell[x]['bias']):.4f}" for x in ARMS))
            lines.append("fluct      " + " | ".join(f"{x}:{sum(cell[x]['fluct']):.4f}" for x in ARMS))
    txt = "\n".join(lines)
    open(os.path.join(OUT, "summary.txt"), "w").write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["real", "permode", "summary"])
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--mu", type=float, default=0.9)
    ap.add_argument("--S", type=int, default=12)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    {"real": part_real, "permode": part_permode, "summary": part_summary}[a.part](a)


if __name__ == "__main__":
    main()
