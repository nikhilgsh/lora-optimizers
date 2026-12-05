"""Toy check of the momentum mechanism behind the strong conditioner's fixed-N batch penalty (setup of
scripts/diag/toy_short_horizon.py / toy_fixedN.py: seed 2, 4 blocks 8 x 32, isotropic noise c0 = 1, isotropic init,
fixed conditioners p in {0, 1/2}, paired seeds, linear lr decay to 0, lr tuned per arm for the last iterate).

Hypothesis H_mom: momentum shrinks the noise in the polar input q, so msign's gain on buried (noise-dominated)
directions rises; strong whitening (p = 1/2) puts those directions on flat modes, so flat-mode effective gain and frozen
flat-mode noise rise. Three update forms (om = mu):
  std    : m <- mu m + (1-mu) g ; q = om m + (1-om) g ; D = L msign(L q R) R           (current toy)
  post   : P_t = L msign(L g_t R) R from the RAW gradient ; m <- mu m + (1-mu) P_t ; q = om m + (1-om) P_t ; D = q
           (momentum averaging kept, but it no longer changes the polar input's noise)
  linear : q as in std ; D = L (L q R) R  (no msign)
All D are Frobenius-normalized to sqrt(r). Realized per-mode gain k_eff = regression slope across seeds of the step's
mode component on the component of the standard momentum input q_ref (same in all forms), per curvature decile.

    python scripts/diag/toy_momentum_mech.py --B 512 --out results/toy_short_horizon/mommech
    python scripts/diag/toy_momentum_mech.py --merge --out results/toy_short_horizon/mommech
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling diag scripts, not an installed package
from toy_short_horizon import setup, direction_fast, binsum, binmedian, tuned, DT, NBIN   # noqa: E402

FORMS = ("std", "post", "linear")
MUS = (0.0, 0.9)
N = 131072
BS = (32, 128, 512, 2048)


def normalize(D, r):
    return D*(math.sqrt(r)/D.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30))


def run(pb, T, B, etas, S, c0, gen, keff_at=(0.25, 0.5)):
    P, F, M, E = 2, len(FORMS), len(MUS), len(etas)
    shape = (P, F, M, E, S) + tuple(pb["W0"].shape)
    W = pb["W0"].expand(shape).clone()
    m = torch.zeros_like(W)            # form state (std/linear: gradient momentum; post: polar-output momentum)
    mref = torch.zeros_like(W)         # standard gradient momentum, for the k_eff reference input
    L = pb["L"][:, None, None, None, None]
    R = pb["R"][:, None, None, None, None]
    mu = torch.tensor(MUS, dtype=DT).reshape(1, 1, M, 1, 1, 1, 1, 1)
    om = mu
    et = etas.reshape(1, 1, 1, E, 1, 1, 1, 1)
    Ur, Ud, lam, bins = pb["Ur"], pb["Ud"], pb["lam"], pb["bins"]
    r = pb["r"]
    rec = {int(round(x*T)): f"t{int(x*100)}" for x in keff_at}
    keff = {}
    for t in range(T):
        f = 1 - t/T
        Z = torch.randn((1, 1, 1, 1, S) + tuple(pb["W0"].shape), generator=gen, dtype=DT)
        g = pb["Gr"] @ W @ pb["Gd"] + math.sqrt(c0/B)*Z
        mref = mu*mref + (1 - mu)*g
        qref = om*mref + (1 - om)*g
        D = torch.empty_like(W)
        # std
        D[:, 0] = direction_fast(qref[:, 0], L[:, 0], R[:, 0], r)
        # post: momentum of polar outputs of the raw gradient
        Pg = direction_fast(g[:, 1].expand_as(W[:, 1]), L[:, 0], R[:, 0], r)
        m[:, 1] = mu[:, 0]*m[:, 1] + (1 - mu[:, 0])*Pg
        D[:, 1] = normalize(om[:, 0]*m[:, 1] + (1 - om[:, 0])*Pg, r)
        # linear
        D[:, 2] = normalize(L[:, 0] @ (L[:, 0] @ qref[:, 2] @ R[:, 0]) @ R[:, 0], r)
        if t in rec:
            Dz, qz = Ur.mT @ D @ Ud, Ur.mT @ qref @ Ud
            dz, dq = Dz - Dz.mean(4, keepdim=True), qz - qz.mean(4, keepdim=True)
            k = (dz*dq).sum(4)/dq.pow(2).sum(4).clamp_min(1e-30)          # (P,F,M,E,nb,r,d)
            keff[rec[t]] = dict(k=binmedian(k, bins), a=binmedian(et[..., 0, :, :, :]*f*k*lam, bins))
        W = W - et*f*D
    z = Ur.mT @ W @ Ud
    loss = (0.5*lam*z.pow(2)).sum((-3, -2, -1)).mean(-1)                 # (P,F,M,E)
    mean, var = z.mean(4), z.var(4, unbiased=True)
    bias = binsum(0.5*lam*(mean.pow(2) - var/S), bins)
    fl = binsum(0.5*lam*var, bins)
    return loss, bias, fl, keff


def cell(a):
    pb = setup(4, 8, 32, 2)
    etas = torch.logspace(a.eta_lo, a.eta_hi, a.neta, dtype=DT)
    T = N//a.B
    gen = torch.Generator().manual_seed(3000 + T)
    t0 = time.time()
    loss, bias, fl, keff = run(pb, T if not a.time_only else 20, a.B, etas, a.S, 1.0, gen)
    if a.time_only:
        dt = time.time() - t0
        print(f"B={a.B} 20 steps {dt:.2f}s -> T={T}: {dt/20*T:.0f}s", flush=True)
        return
    rows = []
    for pi, p in enumerate((0.0, 0.5)):
        for fi, form in enumerate(FORMS):
            for mi, mu in enumerate(MUS):
                e, l, k, br = tuned(etas, loss[pi, fi, mi])
                rows.append(dict(B=a.B, T=T, p=p, form=form, mu=mu, eta=e, loss=l, k=k, bracketed=br,
                                 bias=bias[pi, fi, mi, k].tolist(), fluct=fl[pi, fi, mi, k].tolist(),
                                 keff={tk: dict(k=v["k"][pi, fi, mi, k].tolist(), a=v["a"][pi, fi, mi, k].tolist())
                                       for tk, v in keff.items()}))
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(etas=etas.tolist(), rows=rows), open(os.path.join(a.out, f"B{a.B}.json"), "w"))
    print(f"B={a.B} T={T} done {time.time() - t0:.1f}s", flush=True)


def merge(a):
    rows = []
    for fn in sorted(glob.glob(os.path.join(a.out, "B*.json"))):
        rows += json.load(open(fn))["rows"]
    Rw = {(r["B"], r["form"], r["mu"], r["p"]): r for r in rows}
    Bs = sorted({r["B"] for r in rows})
    L = ["# N=131072. R = L(p=1/2)/L(p=0) at the tuned lr; eta ratio = eta*(1/2)/eta*(0); * = lr optimum at grid edge"]
    for form in FORMS:
        for mu in MUS:
            parts = []
            for B in Bs:
                a0, a1 = Rw[(B, form, mu, 0.0)], Rw[(B, form, mu, 0.5)]
                fl = ("" if a0["bracketed"] else "*") + ("" if a1["bracketed"] else "*")
                parts.append(f"B={B}: R={a1['loss']/a0['loss']:.3f}{fl} (L {a0['loss']:.4f}/{a1['loss']:.4f},"
                             f" eta x{a1['eta']/a0['eta']:.2f})")
            L.append(f"{form:<6} mu={mu}: " + " | ".join(parts))
    Bmax = max(Bs)
    L.append(f"\n# per-decile (p1/2 - p0) bias | fluct at B={Bmax} (decile 0 = flattest); flat = deciles 0-3")
    for form in FORMS:
        for mu in MUS:
            a0, a1 = Rw[(Bmax, form, mu, 0.0)], Rw[(Bmax, form, mu, 0.5)]
            db = [y - x for x, y in zip(a0["bias"], a1["bias"])]
            df = [y - x for x, y in zip(a0["fluct"], a1["fluct"])]
            L.append(f"{form:<6} mu={mu}: bias sum {sum(db):+.4f} flat {sum(db[:4]):+.4f} | fluct sum {sum(df):+.4f}"
                     f" flat {sum(df[:4]):+.4f}")
    if 512 in Bs:
        L.append("\n# B=512: realized per-mode gain k_eff (median per decile; deciles 0-3 flat avg | 6-9 sharp avg) "
                 "and per-step contraction a = eta_t k lambda, at t/T = 0.25")
        for form in FORMS:
            for mu in MUS:
                for p in (0.0, 0.5):
                    r_ = Rw[(512, form, mu, p)]["keff"]["t25"]
                    k, aa = r_["k"], r_["a"]
                    L.append(f"{form:<6} mu={mu} p={p}: k flat {sum(k[:4])/4:.3g} sharp {sum(k[6:])/4:.3g}"
                             f" (flat/sharp {sum(k[:4])/max(sum(k[6:]), 1e-30):.2f}) | a flat {sum(aa[:4])/4:.3g}"
                             f" sharp {sum(aa[6:])/4:.3g}")
        L.append("\n# B=512 flat-decile k_eff ratio mu=0.9 / mu=0 at t/T = 0.25, per form and p")
        for form in FORMS:
            for p in (0.0, 0.5):
                k0 = Rw[(512, form, 0.0, p)]["keff"]["t25"]["k"]
                k9 = Rw[(512, form, 0.9, p)]["keff"]["t25"]["k"]
                L.append(f"{form:<6} p={p}: {sum(k9[:4])/max(sum(k0[:4]), 1e-30):.2f}")
    txt = "\n".join(L)
    open(os.path.join(a.out, "summary.txt"), "w").write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/toy_short_horizon/mommech")
    ap.add_argument("--B", type=int, default=512)
    ap.add_argument("--S", type=int, default=8)
    ap.add_argument("--neta", type=int, default=22)
    ap.add_argument("--eta_lo", type=float, default=-3.0)
    ap.add_argument("--eta_hi", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--time_only", action="store_true")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    merge(a) if a.merge else cell(a)


if __name__ == "__main__":
    main()
