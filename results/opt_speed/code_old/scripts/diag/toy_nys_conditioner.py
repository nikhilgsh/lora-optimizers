"""Batch-dependent online conditioners in the linearized-polar toy: does an UNCENTERED diag + rank-k (Nystrom-like)
conditioner degrade with batch at fixed token budget, while diagonal-only and centered rank-k do not?

Problem: make_problem (seed 2; nb=4 blocks r x d = 8 x 32; G_r, G_d with random eigenbases, so the curvature basis is
not the coordinate basis). Per-example gradient noise curvature-aligned: Sigma = c0 [alpha (G_r (x) G_d)/mean(lambda)
+ (1-alpha) I], alpha = 0.8, sampled as sqrt(c0) [sqrt(alpha/mean lambda) G_r^1/2 Z1 G_d^1/2 + sqrt(1-alpha) Z2].
Optimizer: m <- mu m + (1-mu) g; q = om m + (1-om) g; D = L msign(L q R) R, Frobenius-normalized to sqrt(r); linear lr
decay to 0. Conditioners (power -1/4 per side, relative damping 1e-4 of the largest eigenvalue, refreshed every 10 steps):
  plain    : L = R = I
  oracle   : L = G_r^-1/4, R = G_d^-1/4
  diag     : diagonal of the EMA (beta 0.99, bias-corrected) statistic S_r = E[g g^T]/d, S_d = E[g^T g]/r
  nys      : diag + top-k correction: C = D^1/2 (I + U (Lam - I) U^T) D^1/2, (Lam, U) the top-k eigenpairs of the
             whitened statistic D^-1/2 S D^-1/2; k = r/4 (r side), d/4 (d side)
  nys_c    : nys built from the CENTERED statistic S - mbar mbar^T (mbar = EMA of g)

    python scripts/diag/toy_nys_conditioner.py --out results/toy_short_horizon
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling diag scripts, not an installed package
from linearized_polar_nqm import make_problem                   # noqa: E402
from toy_short_horizon import direction_fast, tuned, DT          # noqa: E402

torch.set_num_threads(4)
VARS = ("plain", "oracle", "diag", "nys", "nys_c")
STAT = ("diag", "nys", "nys_c")
ALPHA, BETA, REFRESH, DAMP = 0.8, 0.99, 10, 1e-4
MOM = ((0.9, 0.9), (0.0, 0.0))
PLAN = {131072: (8, 32, 128, 512), 524288: (32, 128, 512)}     # N=524288 B=8 (T=65536, ~2.4 h/cell) skipped: cost


def setup(seed=2, nb=4, r=8, d=32):
    pr = make_problem(1, nb, r, d, DT, seed=seed)
    Gr, Gd, W0 = pr["Gr"][0, 0, 0], pr["Gd"][0, 0, 0], pr["W0"][0, 0, 0]
    lr_, Ur = torch.linalg.eigh(Gr)
    ld, Ud = torch.linalg.eigh(Gd)
    lam = lr_[..., :, None]*ld[..., None, :]
    return dict(Gr=Gr, Gd=Gd, W0=W0, Ur=Ur, Ud=Ud, lr=lr_, ld=ld, lam=lam, meanlam=lam.mean().item(),
                Gr_h=(Ur*lr_.sqrt()[..., None, :]) @ Ur.mT, Gd_h=(Ud*ld.sqrt()[..., None, :]) @ Ud.mT,
                Lo=(Ur*lr_.pow(-0.25)[..., None, :]) @ Ur.mT, Ro=(Ud*ld.pow(-0.25)[..., None, :]) @ Ud.mT, r=r, d=d)


def noise(pb, shape, gen, c0):
    Z1 = torch.randn(shape, generator=gen, dtype=DT)
    Z2 = torch.randn(shape, generator=gen, dtype=DT)
    return math.sqrt(c0)*(math.sqrt(ALPHA/pb["meanlam"])*(pb["Gr_h"] @ Z1 @ pb["Gd_h"]) + math.sqrt(1 - ALPHA)*Z2)


def _safe_eigh(S):
    """eigh in float64 on a finite, symmetrized, slightly jittered copy: diverging lr cells produce non-finite or
    degenerate statistics, which made float32 eigh fail to converge; those cells are discarded by the lr tuning."""
    S = torch.nan_to_num(S.double(), nan=0.0, posinf=0.0, neginf=0.0)
    S = 0.5*(S + S.mT)
    n = S.shape[-1]
    scale = torch.diagonal(S, dim1=-2, dim2=-1).abs().amax(-1).clamp_min(1e-30)
    S = S + 1e-12*scale[..., None, None]*torch.eye(n, dtype=S.dtype)
    ev, U = torch.linalg.eigh(S)
    return ev.to(DT), U.to(DT)


def mpow(S, p):
    ev, U = _safe_eigh(S)
    ev = ev.clamp_min(0)
    ev = ev/ev[..., -1:].clamp_min(1e-30) + DAMP
    return (U*ev.pow(p)[..., None, :]) @ U.mT


def nys_matrix(S, k):
    """D^1/2 (I + U (Lam - I) U^T) D^1/2 with D = diag(S), (Lam, U) the top-k eigenpairs of D^-1/2 S D^-1/2."""
    dg = torch.diagonal(S, dim1=-2, dim2=-1).clamp_min(1e-30)
    s = dg.rsqrt()
    Wh = s[..., :, None]*S*s[..., None, :]
    ev, V = _safe_eigh(Wh)
    Vk, lk = V[..., -k:], ev[..., -k:]
    n = S.shape[-1]
    M = torch.eye(n, dtype=S.dtype) + (Vk*(lk - 1)[..., None, :]) @ Vk.mT
    h = dg.sqrt()
    return h[..., :, None]*M*h[..., None, :], Vk, s


def conditioners(var, Sr, Sd, mr, md, r, d):
    if var == "diag":
        lr_ = torch.diagonal(Sr, dim1=-2, dim2=-1)
        ld = torch.diagonal(Sd, dim1=-2, dim2=-1)
        lr_ = lr_/lr_.amax(-1, keepdim=True) + DAMP
        ld = ld/ld.amax(-1, keepdim=True) + DAMP
        return torch.diag_embed(lr_.pow(-0.25)), torch.diag_embed(ld.pow(-0.25))
    if var == "nys_c":
        Sr = Sr - (mr @ mr.mT)/d
        Sd = Sd - (md.mT @ md)/r
    Cr, _, _ = nys_matrix(Sr, max(1, r//4))
    Cd, _, _ = nys_matrix(Sd, max(1, d//4))
    return mpow(Cr, -0.25), mpow(Cd, -0.25)


def run(pb, T, B, etas, S, c0, gen, mid_probe=True):
    V, M, E = len(VARS), len(MOM), len(etas)
    r, d = pb["r"], pb["d"]
    shape = (V, M, E, S) + tuple(pb["W0"].shape)
    W = pb["W0"].expand(shape).clone()
    m = torch.zeros_like(W)
    mu = torch.tensor([x[0] for x in MOM], dtype=DT).reshape(1, M, 1, 1, 1, 1, 1)
    om = torch.tensor([x[1] for x in MOM], dtype=DT).reshape(1, M, 1, 1, 1, 1, 1)
    et = etas.reshape(1, 1, E, 1, 1, 1, 1)
    nb = pb["W0"].shape[0]
    I_r, I_d = torch.eye(r, dtype=DT), torch.eye(d, dtype=DT)
    L = I_r.expand(shape[:-2] + (r, r)).clone()
    R = I_d.expand(shape[:-2] + (d, d)).clone()
    L[1], R[1] = pb["Lo"], pb["Ro"]
    si = [VARS.index(v) for v in STAT]
    Sr = torch.zeros((len(si),) + shape[1:-2] + (r, r), dtype=DT)
    Sd = torch.zeros((len(si),) + shape[1:-2] + (d, d), dtype=DT)
    mg = torch.zeros((len(si),) + shape[1:], dtype=DT)
    probe = None
    for t in range(T):
        f = 1 - t/T
        g = pb["Gr"] @ W @ pb["Gd"] + noise(pb, (1, 1, 1, S) + tuple(pb["W0"].shape), gen, c0/B)
        gs = g[si]
        Sr.mul_(BETA).add_((gs @ gs.mT)/d, alpha=1 - BETA)
        Sd.mul_(BETA).add_((gs.mT @ gs)/r, alpha=1 - BETA)
        mg.mul_(BETA).add_(gs, alpha=1 - BETA)
        if t % REFRESH == 0:
            bc = 1 - BETA**(t + 1)
            for j, vi in enumerate(si):
                L[vi], R[vi] = conditioners(VARS[vi], Sr[j]/bc, Sd[j]/bc, mg[j]/bc, mg[j]/bc, r, d)
        if mid_probe and t == T//2:
            probe = mid_state(pb, W, Sr/(1 - BETA**(t + 1)), mg/(1 - BETA**(t + 1)), si)
        m = mu*m + (1 - mu)*g
        q = om*m + (1 - om)*g
        W = W - et*f*direction_fast(q, L, R, r)
    z = pb["Ur"].mT @ W @ pb["Ud"]
    loss = (0.5*pb["lam"]*z.pow(2)).sum((-3, -2, -1)).mean(-1)          # (V,M,E)
    return loss, probe


def mid_state(pb, W, Sr, mg, si):
    """Fraction of the mean gradient's r-side energy inside the rank-k subspace (in original coordinates) of the
    uncentered nys statistic, vs the curvature top-k subspace; per (M, E), mean over seeds/blocks."""
    j = STAT.index("nys")
    gbar = (pb["Gr"] @ W[si[j]] @ pb["Gd"])                               # (M,E,S,nb,r,d)
    _, Vk, s = nys_matrix(Sr[j], max(1, pb["r"]//4))
    Q, _ = torch.linalg.qr(Vk/s[..., :, None])                            # D^1/2 U: the correction's span in original coords
    def frac(P):
        e = (P.mT @ gbar).pow(2).sum((-2, -1))
        return (e/gbar.pow(2).sum((-2, -1)).clamp_min(1e-30))
    k = max(1, pb["r"]//4)
    Uc = pb["Ur"][..., -k:]                                               # top-k curvature eigvecs of G_r
    return dict(gbar_in_nys=frac(Q).mean((-2, -1)), gbar_in_curv=frac(Uc.expand(Q.shape[:-2] + Uc.shape[-2:])).mean((-2, -1)))


def swap_test(pb, Wstate, Bs_build, B_apply, c0, K, gen):
    """Expected statistic built at Bs_build vs at B_apply (analytic: gbar gbar^T + E[xi xi^T]/B), conditioner from each
    (variants diag / nys / nys_c), applied to the same K draws of B_apply minibatch gradients at Wstate.
    Returns per variant and build batch: -dL* = g1^2 / (2 (h_sig + h_noise)), g1, h_sig, h_noise (block-summed)."""
    r, d = pb["r"], pb["d"]
    gbar = pb["Gr"] @ Wstate @ pb["Gd"]                                    # (nb,r,d)
    trGd, trGr = torch.diagonal(pb["Gd"], dim1=-2, dim2=-1).sum(-1), torch.diagonal(pb["Gr"], dim1=-2, dim2=-1).sum(-1)
    a = ALPHA/pb["meanlam"]
    Er = c0*(a*pb["Gr"]*trGd[..., None, None] + (1 - ALPHA)*d*torch.eye(r, dtype=DT))   # E[xi xi^T] r side
    Ed = c0*(a*pb["Gd"]*trGr[..., None, None] + (1 - ALPHA)*r*torch.eye(d, dtype=DT))
    draws = gbar + noise(pb, (K,) + tuple(gbar.shape), gen, c0/B_apply)   # (K,nb,r,d)
    out = {}
    for var in ("diag", "nys", "nys_c"):
        for Bb in Bs_build:
            Sr = (gbar @ gbar.mT + Er/Bb)/d
            Sd = (gbar.mT @ gbar + Ed/Bb)/r
            L, R = conditioners(var, Sr, Sd, gbar, gbar, r, d)
            Dl = direction_fast(draws, L, R, r)                            # (K,nb,r,d)
            g1 = (gbar*Dl).sum((-3, -2, -1)).mean()
            Dm = Dl.mean(0)
            quad = lambda X: (X*(pb["Gr"] @ X @ pb["Gd"])).sum((-3, -2, -1))
            dev = Dl - Dm
            hn = quad(dev).sum()/(K - 1)
            hs = quad(Dm) - hn/K
            out[f"{var}_B{Bb}"] = dict(dL=(g1**2/(2*(hs + hn))).item(), g1=g1.item(), h_sig=hs.item(), h_noise=hn.item())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/toy_short_horizon")
    ap.add_argument("--S", type=int, default=8)
    ap.add_argument("--time_only", action="store_true")
    ap.add_argument("--cell", default=None, help="run one cell 'N:B' and write <out>/nys_cells/N_B.json (for fan-out)")
    ap.add_argument("--merge", action="store_true", help="read <out>/nys_cells/*.json, run the swap test, write tables")
    ap.add_argument("--eta_lo", type=float, default=-2.75)
    ap.add_argument("--eta_hi", type=float, default=-0.25)
    a = ap.parse_args()
    pb = setup()
    etas = torch.logspace(a.eta_lo, a.eta_hi, 16, dtype=DT)
    if a.time_only:
        t0 = time.time()
        run(pb, 30, 128, etas, a.S, 1.0, torch.Generator().manual_seed(0), mid_probe=False)
        print(f"30 steps {time.time() - t0:.2f}s")
        return
    celldir = os.path.join(a.out, "nys_cells")
    os.makedirs(celldir, exist_ok=True)
    if a.cell is not None:
        N, B = (int(x) for x in a.cell.split(":"))
        T = N//B
        t0 = time.time()
        loss, probe = run(pb, T, B, etas, a.S, 1.0, torch.Generator().manual_seed(3000 + T))
        rows = []
        for vi, v in enumerate(VARS):
            for mi, (mu, om) in enumerate(MOM):
                e, l, k, br = tuned(etas, loss[vi, mi])
                row = dict(N=N, B=B, T=T, var=v, mu=mu, eta=e, loss=l, k=k, bracketed=br,
                           loss_curve=loss[vi, mi].tolist())
                if v == "nys":
                    row["gbar_in_nys"] = probe["gbar_in_nys"][mi, k].item()
                    row["gbar_in_curv"] = probe["gbar_in_curv"][mi, k].item()
                rows.append(row)
        json.dump(dict(rows=rows, etas=etas.tolist(), sec=time.time() - t0),
                  open(os.path.join(celldir, f"{N}_{B}.json"), "w"))
        print(f"N={N} B={B} T={T} done {time.time() - t0:.1f}s", flush=True)
        return
    rows = []
    if a.merge:
        for N, Bs in PLAN.items():
            for B in Bs:
                rows += json.load(open(os.path.join(celldir, f"{N}_{B}.json")))["rows"]
    else:
        for N, Bs in PLAN.items():
            for B in Bs:
                T = N//B
                t0 = time.time()
                loss, probe = run(pb, T, B, etas, a.S, 1.0, torch.Generator().manual_seed(3000 + T))
                for vi, v in enumerate(VARS):
                    for mi, (mu, om) in enumerate(MOM):
                        e, l, k, br = tuned(etas, loss[vi, mi])
                        row = dict(N=N, B=B, T=T, var=v, mu=mu, eta=e, loss=l, k=k, bracketed=br)
                        if v == "nys":
                            row["gbar_in_nys"] = probe["gbar_in_nys"][mi, k].item()
                            row["gbar_in_curv"] = probe["gbar_in_curv"][mi, k].item()
                        rows.append(row)
                print(f"N={N} B={B} T={T} done {time.time() - t0:.1f}s", flush=True)
    # swap analog: state = plain p=0 trajectory at mid-run of the largest-B N=131072 cell is not stored; use a fresh
    # short plain run to the same fraction (lr = plain's tuned lr at that cell, mu=0.9), first seed / all blocks.
    Bl = max(PLAN[131072]); T = 131072//Bl
    pl = [r for r in rows if r["N"] == 131072 and r["B"] == Bl and r["var"] == "plain" and r["mu"] == 0.9][0]
    gen = torch.Generator().manual_seed(4242)
    W = pb["W0"].clone(); m = torch.zeros_like(W)
    I_r, I_d = torch.eye(pb["r"], dtype=DT), torch.eye(pb["d"], dtype=DT)
    for t in range(T//2):
        g = pb["Gr"] @ W @ pb["Gd"] + noise(pb, tuple(W.shape), gen, 1.0/Bl)
        m = 0.9*m + 0.1*g
        q = 0.9*m + 0.1*g
        W = W - pl["eta"]*(1 - t/T)*direction_fast(q, I_r, I_d, pb["r"])
    swaps = swap_test(pb, W, (8, Bl), Bl, 1.0, 256, torch.Generator().manual_seed(7))
    json.dump(dict(etas=etas.tolist(), rows=rows, swap=dict(B_apply=Bl, state="plain mu=0.9 mid-run", res=swaps)),
              open(os.path.join(a.out, "nys_conditioner.json"), "w"))
    Rw = {(r["N"], r["B"], r["mu"], r["var"]): r for r in rows}
    lines = ["# tuned last-iterate loss; R = L(var)/L(plain); * = lr optimum at grid edge; nys row also: fraction of "
             "mean-gradient r-side energy in the uncentered rank-k subspace | in the top-k curvature subspace (mid-run)"]
    for N, Bs in PLAN.items():
        for mu, _ in MOM:
            lines.append(f"N={N} mu={mu}")
            for B in Bs:
                base = Rw[(N, B, mu, "plain")]["loss"]
                ex = Rw[(N, B, mu, "nys")]
                lines.append(f"   B={B:<4} T={N//B:<6} " + "  ".join(
                    f"{v}: {Rw[(N, B, mu, v)]['loss']:.4f} R={Rw[(N, B, mu, v)]['loss']/base:.3f}"
                    f"{'' if Rw[(N, B, mu, v)]['bracketed'] else '*'}" for v in VARS)
                    + f"   overlap nys {ex['gbar_in_nys']:.3f} curv {ex['gbar_in_curv']:.3f}")
    lines.append(f"\n# conditioner swap at B_apply={Bl} (state: plain mu=0.9 mid-run): ratio built-at-B{Bl} / built-at-B8")
    for var in ("diag", "nys", "nys_c"):
        lo, hi = swaps[f"{var}_B8"], swaps[f"{var}_B{Bl}"]
        lines.append(f"{var:<6} -dL* {hi['dL']/lo['dL']:.3f}  g1 {hi['g1']/lo['g1']:.3f}  h_sig {hi['h_sig']/lo['h_sig']:.3f}"
                     f"  h_noise {hi['h_noise']/lo['h_noise']:.3f}")
    txt = "\n".join(lines)
    open(os.path.join(a.out, "nys_conditioner.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
