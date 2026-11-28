"""Finite-sample check of the sample-eigenvector rule for the d-side metric family.

Companion of results/eigvec_justification/derivation.md.  Everything is Gaussian simulation in float64 on CPU.
Rows are z = C^{1/2} x with x standard normal, so by rotation invariance C is taken diagonal without loss.

Sub-commands
  spiked   Sections B(1)-(3): for a population spectrum (top-k from a saved F1 member, bulk flat or power law),
           n blocks of r rows -> sample average -> (1) oracle eigenvalue maps on the SAMPLE eigenvectors,
           (2) the member with the POPULATION eigenvectors, (3) the cross-step fit of the scalars from fresh
           blocks.  Losses: J of the note (least-squares form L) and the KL loss tr(YC) - log det(YC) - d.
  fit      Small-d test of Proposition 8: directions fitted by the unbiased cross-step objective against the
           sample eigenvectors, for Gaussian blocks and for blocks with a common random scale.
  check    Float64 checks of Propositions 1, 4, 5 and 8 at d = 12.

Usage
  python scripts/diag/eigvec_justification.py check
  python scripts/diag/eigvec_justification.py spiked --side 3.q_proj.B --bulk power --n 100 --seeds 3
  python scripts/diag/eigvec_justification.py fit --side 3.q_proj.B --n 25,50,100,200
"""
import argparse
import math
import time

import numpy as np
import torch

SAVE = "/mnt/ceph/users/nghosh/dside_kl_fit/family_floor"
DT = torch.float64


# ----------------------------------------------------------------------------------------------------------------
# spectra
# ----------------------------------------------------------------------------------------------------------------
def load_top(side, step=250):
    """Fitted weights K of the saved F1 member (units in which its level is 1), descending, and the width d."""
    o = torch.load(f"{SAVE}/{side}_step{step}.pt", map_location="cpu", weights_only=False)
    K = torch.sort(o["F1"]["K"].to(DT), descending=True).values
    return K, o["D0"].numel(), float(o["F1"]["w"]), float(o["F1"]["score"]), float(o["F0"]["score"])


def bulk_power(kmin, k, d):
    """lam_j = kmin (j/k)^-alpha for j = k+1..d with alpha solved from S2/S1 = 1 (the fitted level is 1)."""
    j = torch.arange(k + 1, d + 1, dtype=DT) / k

    def ratio(al):
        lam = kmin * j ** (-al)
        return float((lam ** 2).sum() / lam.sum())

    # the ratio falls and then rises again for steep bulks; the shallow root is the one used
    lo, hi = 0.0, min((0.05 * i for i in range(1, 80)), key=ratio)
    assert ratio(lo) > 1 > ratio(hi), (ratio(lo), ratio(hi))
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ratio(mid) > 1 else (lo, mid)
    al = 0.5 * (lo + hi)
    return kmin * j ** (-al), al


def make_spectrum(side, bulk, d=None, k=None):
    K, d0, w, f1, f0 = load_top(side)
    k0 = K.numel()
    if d is not None and d != d0:  # shrunken copy with the same d : k ratio, every (d0/d)-th weight
        st = d0 // d
        K = K[st // 2::st]
    d = d or d0
    k = K.numel()
    if bulk == "flat":
        rest, al = torch.ones(d - k, dtype=DT), 0.0
    else:
        rest, al = bulk_power(float(K[-1]), k, d)
    lam = torch.cat([K, rest])
    return lam, k, dict(side=side, d=d, k=k, alpha=al, kmax=float(K[0]), kmin=float(K[-1]), F1=f1, F0=f0, k0=k0)


# ----------------------------------------------------------------------------------------------------------------
# losses of a member Y = w P + sum_i y_i u_i u_i^T against C = diag(lam)
# ----------------------------------------------------------------------------------------------------------------
class Member:
    """Exact normal-equation blocks for atoms u_i u_i^T (columns of U) and P = I - U U^T."""

    def __init__(self, U, lam):
        CU = lam[:, None] * U
        self.A = U.T @ CU
        self.a = torch.diagonal(self.A).clone()
        self.a2 = (CU * CU).sum(0)
        self.G = self.A * self.A
        self.giP = self.a2 - self.G.sum(1)
        self.psiP = lam.sum() - self.a.sum()
        self.gPP = (lam ** 2).sum() - 2 * self.a2.sum() + self.G.sum()
        self.d, self.k = U.shape
        self.logdetC = torch.log(lam).sum()

    def NQ(self, y, w):
        N = (y * self.a).sum() + w * self.psiP
        Q = y @ self.G @ y + 2 * w * (y * self.giP).sum() + w * w * self.gPP
        return N, Q

    def J(self, y, w):
        N, Q = self.NQ(y, w)
        return float(1 - N / torch.sqrt(self.d * Q))

    def KL(self, y, w):
        """tr(YC) - log det(YC) - d, per coordinate; +inf if Y is not positive definite."""
        if w <= 0 or (y <= 0).any():
            return float("inf")
        N, _ = self.NQ(y, w)
        ld = torch.log(y).sum() + (self.d - self.k) * math.log(float(w)) + self.logdetC
        return float((N - ld - self.d) / self.d)

    def oracle_full(self):
        """All k weights and the level (k+1 atoms)."""
        Psi = torch.zeros(self.k + 1, self.k + 1, dtype=DT)
        Psi[:-1, :-1] = self.G
        Psi[:-1, -1] = Psi[-1, :-1] = self.giP
        Psi[-1, -1] = self.gPP
        psi = torch.cat([self.a, self.psiP[None]])
        xi = torch.linalg.solve(Psi, psi)
        return xi[:-1], xi[-1]

    def two_atom(self, Kw):
        """(w, kappa) for atoms P and U K^-1 U^T: system (6) of the note, exact entries."""
        q = 1 / Kw
        f, g, e = (q * self.a).sum(), q @ self.G @ q, (q * self.giP).sum()
        sol = torch.linalg.solve(torch.stack([torch.stack([self.gPP, e]), torch.stack([e, g])]), torch.stack([self.psiP, f]))
        return sol[0], sol[1]

    def oracle_KL(self):
        return 1 / self.a, (self.d - self.k) / self.psiP


def population_member(lam, k):
    S1, S2 = lam[k:].sum(), (lam[k:] ** 2).sum()
    d = lam.numel()
    J = float(1 - torch.sqrt((k + S1 * S1 / S2) / d))
    KL = float(((d - k) * torch.log(S1 / (d - k)) - torch.log(lam[k:]).sum()) / d)
    return J, KL, float(S1 / S2)


# ----------------------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------------------
def weights(n, kind, decay):
    if kind == "uniform":
        return torch.full((n,), 1.0 / n, dtype=DT)
    w = decay ** torch.arange(n - 1, -1, -1, dtype=DT)
    return w / w.sum()


def sample_average(lam, r, om, gen, keep=False, scale=None):
    d = lam.numel()
    sq = torch.sqrt(lam)
    M = torch.zeros(d, d, dtype=DT)
    Zs = []
    for s in range(om.numel()):
        Z = torch.randn(r, d, dtype=DT, generator=gen) * sq / math.sqrt(r)
        if scale is not None:
            Z = Z * math.sqrt(float(scale[s]))
        M.add_(Z.T @ Z, alpha=float(om[s]))
        if keep:
            Zs.append(Z)
    return M, (torch.stack(Zs) if keep else None)


def cross_fit(U, Kw, lam, r, n_f, gen, all_pairs):
    """Unbiased cross-step estimates (7), (8) of the note from n_f fresh blocks, for the 2-atom and the (k+1)-atom system."""
    d, k = U.shape
    sq = torch.sqrt(lam)
    Z = torch.randn(n_f, r, d, dtype=torch.float64, generator=gen) * sq / math.sqrt(r)
    V = Z @ U
    q = 1 / Kw
    lin_a = float(((Z * Z).sum((1, 2)) - (V * V).sum((1, 2))).mean())
    VtV = V.transpose(1, 2) @ V  # (n_f, k, k) = U^T M_s U
    psi = torch.diagonal(VtV, dim1=1, dim2=2).mean(0)
    pairs = [(s, t) for s in range(n_f) for t in range(s + 1, n_f)] if all_pairs else [(2 * i, 2 * i + 1) for i in range(n_f // 2)]
    b = e = g = 0.0
    G = torch.zeros(k, k, dtype=DT)
    giP = torch.zeros(k, dtype=DT)
    for s, t in pairs:
        Gst = Z[s] @ Z[t].T - V[s] @ V[t].T
        b += float((Gst * Gst).sum())
        VGV = V[s].T @ Gst @ V[t]
        dg = torch.diagonal(VGV)
        giP += dg
        e += float((q * dg).sum())
        H = VtV[s] * VtV[t]
        G += H
        g += float(q @ H @ q)
    m = len(pairs)
    b, e, g, G, giP = b / m, e / m, g / m, G / m, giP / m
    f = float((q * psi).sum())
    two = torch.linalg.solve(torch.tensor([[b, e], [e, g]], dtype=DT), torch.tensor([lin_a, f], dtype=DT))
    Psi = torch.zeros(k + 1, k + 1, dtype=DT)
    Psi[:-1, :-1], Psi[:-1, -1], Psi[-1, :-1], Psi[-1, -1] = G, giP, giP, b
    full = torch.linalg.lstsq(Psi, torch.cat([psi, torch.tensor([lin_a], dtype=DT)])[:, None]).solution[:, 0]
    return (two[0], two[1]), (full[:-1], full[-1]), (1 / psi, (d - k) / lin_a)


# ----------------------------------------------------------------------------------------------------------------
# spiked: B(1)-(3)
# ----------------------------------------------------------------------------------------------------------------
def run_spiked(a):
    lam, k, info = make_spectrum(a.side, a.bulk, a.d)
    d, r = lam.numel(), a.r
    Jpop, KLpop, wpop = population_member(lam, k)
    out = []
    P = out.append
    P(f"### {a.side} bulk={a.bulk} d={d} k={k} r={r} | top weights {info['kmax']:.1f}..{info['kmin']:.2f}, bulk exponent {info['alpha']:.3f}, "
      f"bulk range {float(lam[k]):.2f}..{float(lam[-1]):.3f} | measured J×: F1 {info['F1']:.3f}  F0 {info['F0']:.3f}")
    P(f"    selection check of Prop. 4: w (lam_k + lam_d) = {wpop * float(lam[k - 1] + lam[-1]):.2f} (>= 2 needed for the top-k set)")
    P("    J columns: pop = population eigenvectors, optimal scalars (unreachable); full = sample eigenvectors, any eigenvalue map (d weights);")
    P("    F* = top-k sample eigenvectors, oracle k weights + level; 2at* = weights frozen at the sample eigenvalues, oracle (w, kappa);")
    P("    plug = sample eigenvalues and the sample level S1/S2, no correction; x24 / xall = (w, kappa) fitted by the cross-step estimators from")
    P(f"    {a.n_fresh} fresh blocks (24 disjoint pairs / all pairs); k+1 x = all k weights + level from the same fresh blocks; ovl = ||U_pop^T U_hat||^2 / k")
    P("    KL/d = (tr(YC) - log det(YC) - d)/d on top-k sample eigenvectors: oracle scalars 1/a_i and mean discarded a; x-fit = the same from fresh blocks (linear statistics only);")
    P("    plug = sample eigenvalues and mean discarded sample eigenvalue (the PPCA maximum-likelihood member); optimism = tr(Y_plug (C - Mbar));")
    P("    best window = index j of the consecutive window of d-k discarded eigenvalues minimising log-mean minus mean-log (0 = discard the top, k = discard the bottom)")
    P("  n  wts  n_eff gamma seed |  J: pop   full    F*    2at*   plug   x24    xall  k+1 x24 k+1 xall | price F*-pop  2at*-F*  xall-2at* |  ovl  | neg y(full) | "
      "KL/d: pop  F*(oracle a_i)  x-fit   plug  optimism/d  level var plug/oracle/x-fit  med lam_hat/a  best window sample/pop | (w,kappa): oracle  x24  xall | sec")
    rows = []
    for n in a.n:
        for kind in a.weights:
            om = weights(n if kind == "uniform" else a.ema_len_mult * n, kind, a.decay if a.decay else (n - 1) / (n + 1))
            neff = 1 / float((om ** 2).sum())
            for seed in range(a.seeds):
                t0 = time.time()
                gen = torch.Generator().manual_seed(1000 * seed + n)
                M, _ = sample_average(lam, r, om, gen)
                ev, Uh = torch.linalg.eigh(M)
                ev, Uh = ev.flip(0), Uh.flip(1)
                del M
                mem = Member(Uh[:, :k].contiguous(), lam)
                ovl = float((Uh[:k, :k] ** 2).sum() / k)
                yF, wF = mem.oracle_full()
                JF = mem.J(yF, wF)
                w2, kap = mem.two_atom(ev[:k])
                J2 = mem.J(kap / ev[:k], w2)
                S1h, S2h = ev[k:].sum(), (ev[k:] ** 2).sum()
                Jplug = mem.J(1 / ev[:k], S1h / S2h)
                yK, wK = mem.oracle_KL()
                KLF, KLplug = mem.KL(yK, wK), mem.KL(1 / ev[:k], (d - k) / S1h)
                if a.full:
                    A = Uh.T @ (lam[:, None] * Uh)
                    adiag = torch.diagonal(A).clone()
                    yfull = torch.linalg.solve(A * A, adiag)
                    Jfull, neg = float(1 - torch.sqrt((adiag * yfull).sum() / d)), int((yfull <= 0).sum())
                    del A
                else:
                    Jfull, neg = float("nan"), -1
                res = {}
                for allp in (False, True):
                    (wx, kx), (yx, wxf), (ykl, wkl) = cross_fit(Uh[:, :k].contiguous(), ev[:k], lam, r, a.n_fresh,
                                                                torch.Generator().manual_seed(7 + 1000 * seed + n), allp)
                    res[allp] = (mem.J(kx / ev[:k], wx), mem.J(yx, wxf), float(wx), float(kx))
                KLx = mem.KL(ykl, wkl)
                win = lambda v: int(torch.argmin(torch.stack([torch.log(v[j:j + d - k].mean()) - torch.log(v[j:j + d - k]).mean() for j in range(k + 1)])))
                opt_plug = float(((a_ := mem.a) / ev[:k] - 1).sum() + (d - k) * (mem.psiP / S1h - 1)) / d
                lvl = (float(S1h / (d - k)), float(mem.psiP / (d - k)), float(1 / wkl))
                sec = time.time() - t0
                P(f"{n:4d} {kind[:3]} {neff:6.1f} {d / (neff * r):.3f}  {seed}   | {Jpop:.4f} {Jfull:.4f} {JF:.4f} {J2:.4f} {Jplug:.4f} {res[False][0]:.4f} {res[True][0]:.4f} "
                  f"{res[False][1]:7.4f} {res[True][1]:7.4f}  |   {JF - Jpop:+.4f}    {J2 - JF:+.4f}   {res[True][0] - J2:+.4f}   | {ovl:.3f} | {neg:5d}       | "
                  f"{KLpop:.4f}  {KLF:.4f}  {KLx:.4f}  {KLplug:.4f}  {opt_plug:.4f}  {lvl[0]:.4f}/{lvl[1]:.4f}/{lvl[2]:.4f}  {float((ev[:k] / mem.a).median()):.3f}  {win(ev)}/{win(lam)} | ({float(w2):.3f},{float(kap):.3f}) ({res[False][2]:.3f},{res[False][3]:.3f}) ({res[True][2]:.3f},{res[True][3]:.3f}) | {sec:.0f}")
                print(out[-1], flush=True)
                rows.append((n, kind, seed, ev, (Uh[:k, :k] ** 2).sum(0), yF, wF, mem.a.clone(), mem.a2.clone()))
                del Uh
    # per-direction detail of the last run against the spiked-model formulas (valid for the flat bulk)
    n, kind, seed, ev, Utop, yF, wF, aa, aa2 = rows[-1]
    gam = d / (neff * r)
    P(f"### per-direction detail, last run (n={n}, {kind}, gamma = d / (n_eff r) = {gam:.3f}); predictions are the spiked-model limits (bulk level 1, separated spikes)")
    P("    ell = population weight; lam_hat = sample eigenvalue [pred. ell + gamma ell/(ell-1)]; c2 = share of u_hat_i inside the population top-k span")
    P("    [pred. (1-gamma/(ell-1)^2)/(1+gamma/(ell-1))]; a = u_hat^T C u_hat [pred. ell^2 / lam(ell)], the KL-optimal weight; K* = oracle weight under L")
    P("   i      ell   lam_hat    pred     c2     pred       a      pred       K*   K*/lam_hat  K*/ell  [1/(1-gamma) = %.3f]" % (1 / (1 - gam)))
    for i in sorted(set([0, 1, 3, 7, 15, 31, 63, 127, 191, 223, 247, k - 1])):
        if i >= k:
            continue
        ell = float(lam[i])
        above = ell > 1 + math.sqrt(gam)
        pl = ell + gam * ell / (ell - 1) if above else (1 + math.sqrt(gam)) ** 2
        pc = (1 - gam / (ell - 1) ** 2) / (1 + gam / (ell - 1)) if above else 0.0
        P(f" {i:4d} {ell:9.2f} {float(ev[i]):9.2f} {pl:9.2f}  {float(Utop[i]):.3f}  {pc:.3f}  {float(aa[i]):9.2f} {ell * ell / pl:9.2f} {1 / float(yF[i]):9.2f}   {1 / float(yF[i]) / float(ev[i]):.3f}     {1 / float(yF[i]) / ell:.3f}")
    P(f"    oracle level w = {float(wF):.4f}; population level S1/S2 = {wpop:.4f}; negative oracle weights: {int((yF <= 0).sum())} of {k}")
    txt = "\n".join(out)
    print(txt.split("### per-direction")[1])
    if a.out:
        with open(a.out, "a") as fh:
            fh.write(txt + "\n\n")


# ----------------------------------------------------------------------------------------------------------------
# fit: directions fitted by the unbiased cross-step objective vs sample eigenvectors (small d)
# ----------------------------------------------------------------------------------------------------------------
def fit_dirs(Z, om, U0, y0, w0, mode, iters, lam, n_rows):
    """Minimise an estimate of L over (U, weights, level) from the sample-eigenvector start.

    mode 'cross': d - 2 tr(Y Mbar) + sum_{s != t} om_s om_t tr(Y M_s Y M_t) / c2   (unbiased, uses the blocks)
    mode 'umvu' : d - 2 tr(Y Mbar) + alpha tr(Y Mbar Y Mbar) - beta tr(Y Mbar)^2   (function of Mbar only)
    mode 'plug' : d - 2 tr(Y Mbar) + tr(Y Mbar Y Mbar)
    """
    n, r, d = Z.shape
    k = U0.shape[1]
    Mbar = torch.einsum("s,sri,srj->ij", om, Z, Z)
    M2 = Mbar @ Mbar
    nM2 = (Mbar * Mbar).sum()
    ZZ = Z @ Z.transpose(1, 2)
    c2 = 1 - float((om ** 2).sum())
    # Y = w (I + H H^T)^-1 = w I + H R H^T with R = -w (I + H^T H)^-1: free H, positive definite, weights below the level
    H = (U0 * torch.sqrt((w0 / y0 - 1).clamp_min(1e-4))).clone().requires_grad_(True)
    lw = torch.tensor(math.log(float(w0)), dtype=DT, requires_grad=True)
    opt = torch.optim.LBFGS([H, lw], lr=1.0, max_iter=1, history_size=30, line_search_fn="strong_wolfe")
    al, be = n_rows ** 2 / ((n_rows + 2) * (n_rows - 1)), n_rows / ((n_rows + 2) * (n_rows - 1))
    eye = torch.eye(k, dtype=DT)

    def obj():
        w = torch.exp(lw)
        R = -w * torch.linalg.inv(eye + H.T @ H)
        HMH = H.T @ Mbar @ H
        N = w * torch.trace(Mbar) + (R * HMH).sum()
        Qp = w * w * nM2 + 2 * w * (R * (H.T @ M2 @ H)).sum() + ((R @ HMH) * (R @ HMH).T).sum()
        if mode == "plug":
            return d - 2 * N + Qp
        if mode == "umvu":
            return d - 2 * N + al * Qp - be * N * N
        V = Z @ H
        B = w * ZZ + V @ R @ V.transpose(1, 2)
        own = (om ** 2 * (B * B).sum((1, 2))).sum()
        return d - 2 * N + (Qp - own) / c2

    hist = {}

    def closure():
        opt.zero_grad()
        v = obj()
        v.backward()
        return v

    for it in range(1, iters + 1):
        opt.step(closure)
        if it in (10, 30, 100, 300, iters):
            with torch.no_grad():
                U, sv, _ = torch.linalg.svd(H, full_matrices=False)
                w = torch.exp(lw)
                y = w / (1 + sv ** 2)
                mem = Member(U, lam)
                yo, wo = mem.oracle_full()
                Wd = y - w
                comm = float(torch.linalg.norm((U * Wd) @ (U.T @ Mbar) - (Mbar @ U) * Wd @ U.T) / (torch.linalg.norm(Wd) * torch.linalg.norm(Mbar)))
                hist[it] = (mem.J(y, w), mem.J(yo, wo), float((U0.T @ U).pow(2).sum() / k), comm, float(obj()))
    return hist


def run_fit(a):
    lam, k, info = make_spectrum(a.side, a.bulk, a.d)
    d, r = lam.numel(), a.r
    Jpop, _, _ = population_member(lam, k)
    out = []
    P = out.append
    P(f"### fit: {a.side} bulk={a.bulk} shrunk to d={d} k={k} r={r} (same d:k:r ratios as the layer) | noise={a.noise} | population-eigenvector J = {Jpop:.4f}")
    P("    start = top-k sample eigenvectors with oracle scalars (F*).  Each fit runs L-BFGS on (U, k weights, level) from that start.")
    P("    J(own) = true J with the fitted scalars; J(orc) = true J of the fitted DIRECTIONS with oracle scalars; ovl = overlap with the start subspace;")
    P("    comm = ||[U W U^T, Mbar]|| / (||W|| ||Mbar||), zero iff the fitted directions are sample eigenvectors")
    P("    n seed | F* start |  objective  iters: J(own) J(orc)  ovl   comm | ...")
    for n in a.n:
        for seed in range(a.seeds):
            gen = torch.Generator().manual_seed(1000 * seed + n)
            om = weights(n, "uniform", 0)
            scale = None
            if a.noise == "blockscale":  # one random scale per block, mean one: E[M_s] = C still holds
                g = torch.randn(n, dtype=DT, generator=gen) * a.sigma
                scale = torch.exp(g - a.sigma ** 2 / 2)
            M, Z = sample_average(lam, r, om, gen, keep=True, scale=scale)
            ev, Uh = torch.linalg.eigh(M)
            ev, Uh = ev.flip(0), Uh.flip(1)
            U0 = Uh[:, :k].contiguous()
            mem = Member(U0, lam)
            y0, w0 = mem.oracle_full()
            Mn = torch.einsum("s,sri,srj->ij", om / (Z * Z).sum((1, 2)), Z, Z)  # each block divided by its trace
            memn = Member(torch.linalg.eigh(Mn)[1].flip(1)[:, :k].contiguous(), lam)
            line = f"{n:5d}  {seed}   | {mem.J(y0, w0):.4f}  | trace-normalised blocks, top-k, oracle scalars: {memn.J(*memn.oracle_full()):.4f} |"
            for mode in a.modes:
                h = fit_dirs(Z, om, U0, y0.clamp_min(1e-3), w0, mode, a.iters, lam, n * r)
                line += f" {mode:5s} " + " ".join(f"{it}: {v[0]:.4f} {v[1]:.4f} {v[2]:.3f} {v[3]:.1e} |" for it, v in h.items())
            P(line)
            print(line, flush=True)
    if a.out:
        with open(a.out, "a") as fh:
            fh.write("\n".join(out) + "\n\n")


# ----------------------------------------------------------------------------------------------------------------
# check: float64 checks of the propositions at d = 12
# ----------------------------------------------------------------------------------------------------------------
def run_check(a):
    import scipy.optimize as so
    rng = np.random.default_rng(0)
    d, k = 12, 3
    lines = []

    def Lsq(Y, C):
        w, V = np.linalg.eigh(C)
        Ch = V * np.sqrt(w) @ V.T
        R = np.eye(len(C)) - Ch @ Y @ Ch
        return (R * R).sum()

    def unpack(x):
        U = np.linalg.qr(x[: d * k].reshape(d, k))[0]
        return np.exp(x[-1]) * np.eye(d) + U * x[d * k: d * k + k] @ U.T

    def x0():
        return np.concatenate([rng.standard_normal(d * k), rng.standard_normal(k), [rng.standard_normal()]])

    for trial in range(3):  # Proposition 4
        lam = np.sort(rng.gamma(1.0, 1.0, d))[::-1] + 0.05
        Q = np.linalg.qr(rng.standard_normal((d, d)))[0]
        C = Q * lam @ Q.T
        ws = np.linspace(1e-3, 50, 50001)
        bound = np.sort((1 - ws[:, None] * lam[None, :]) ** 2, axis=1)[:, : d - k].sum(1).min()
        best = min(so.minimize(lambda x: Lsq(unpack(x), C), x0(), method="L-BFGS-B", options=dict(maxiter=2000)).fun for _ in range(20))
        lines.append(f"Prop 4  trial {trial}: Eckart-Young value {bound:.6f}   best of 20 L-BFGS starts over F {best:.6f}   difference {best - bound:+.1e}")
    for trial in range(3):  # Proposition 1: linear criterion, weights free, best consecutive window
        al = np.sort(rng.gamma(1.0, 1.0, d))[::-1] + 0.05
        Qm = np.linalg.qr(rng.standard_normal((d, d)))[0]
        A = Qm * al @ Qm.T
        E = [np.log(al[j:j + d - k].mean()) - np.log(al[j:j + d - k]).mean() for j in range(k + 1)]
        val = d + np.log(al).sum() + (d - k) * min(E)

        def kl(x):
            U = np.linalg.qr(x[: d * k].reshape(d, k))[0]
            w, y = np.exp(x[-1]), np.exp(x[d * k: d * k + k])
            Y = w * np.eye(d) + U * (y - w) @ U.T
            return np.trace(Y @ A) - np.linalg.slogdet(Y)[1]

        best = min(so.minimize(kl, x0(), method="L-BFGS-B", options=dict(maxiter=3000)).fun for _ in range(20))
        lines.append(f"Prop 1  trial {trial}: window formula {val:.6f} (best window j = {int(np.argmin(E))}, bottom = {k})   best of 20 L-BFGS starts over F {best:.6f}   difference {best - val:+.1e}")
    ell, c2 = 7.0, 0.6  # Proposition 5
    u = np.eye(d)[0]
    v = np.sqrt(c2) * np.eye(d)[0] + np.sqrt(1 - c2) * np.eye(d)[1]
    C = np.eye(d) + (ell - 1) * np.outer(u, u)
    aa, aa2 = v @ C @ v, v @ C @ C @ v
    g = lambda y: Lsq(np.eye(d) + (y - 1) * np.outer(v, v), C)
    rr = so.minimize_scalar(g, bounds=(-3, 3), method="bounded", options=dict(xatol=1e-12))
    lines.append(f"Prop 5  y* numeric {rr.x:.8f}  formula 1 + (a - a2)/a^2 = {1 + (aa - aa2) / aa ** 2:.8f}  DGJ-form {1 - ell * (ell - 1) * c2 / (ell * c2 + 1 - c2) ** 2:.8f}"
                 f"   gain {g(1) - rr.fun:.8f}  formula (a2 - a)^2/a^2 = {(aa2 - aa) ** 2 / aa ** 2:.8f}")
    N = 40  # Proposition 8
    lam = np.sort(rng.gamma(1.0, 1.0, d))[::-1] + 0.05
    al, be = N * N / ((N + 2) * (N - 1)), N / ((N + 2) * (N - 1))

    def Lt(Y, M):
        YM = Y @ M
        return d - 2 * np.trace(YM) + al * np.trace(YM @ YM) - be * np.trace(YM) ** 2

    Y = np.diag(1 / (lam + 0.3)) + 0.05
    acc = []
    for _ in range(20000):
        Z = rng.standard_normal((N, d)) * np.sqrt(lam)
        acc.append(Lt(Y, Z.T @ Z / N))
    lines.append(f"Prop 8  Monte-Carlo mean of the M-only unbiased estimate {np.mean(acc):.4f} +- {np.std(acc) / np.sqrt(len(acc)):.4f}   true L {Lsq(Y, np.diag(lam)):.4f}")
    Z = rng.standard_normal((N, d)) * np.sqrt(lam)
    M = Z.T @ Z / N
    best = (np.inf, None)
    for _ in range(20):
        res = so.minimize(lambda x: Lt(unpack(x), M), x0(), method="L-BFGS-B", options=dict(maxiter=3000, ftol=1e-15, gtol=1e-9))
        if res.fun < best[0]:
            best = (res.fun, res.x)
    Yb = unpack(best[1])
    lines.append(f"Prop 8  minimiser of the M-only unbiased estimate over F: value {best[0]:.6f}, commutator ||[Y, M]|| / (||Y|| ||M||) = "
                 f"{np.linalg.norm(Yb @ M - M @ Yb) / np.linalg.norm(Yb) / np.linalg.norm(M):.1e}")
    print("\n".join(lines))
    if a.out:
        with open(a.out, "w") as fh:
            fh.write("\n".join(lines) + "\n")


def ints(s):
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("spiked", "fit", "check"):
        p = sub.add_parser(name)
        p.add_argument("--side", default="3.q_proj.B")
        p.add_argument("--bulk", default="power", choices=["power", "flat"])
        p.add_argument("--d", type=int, default=None, help="shrink the spectrum to this width (same d:k ratio)")
        p.add_argument("--r", type=int, default=256, help="rows per block")
        p.add_argument("--n", type=ints, default=[100], help="blocks in the sample average")
        p.add_argument("--weights", type=lambda s: s.split(","), default=["uniform"], help="uniform and/or ema")
        p.add_argument("--decay", type=float, default=0.0, help="ema decay; 0 picks (n-1)/(n+1) so that n_eff = n")
        p.add_argument("--ema_len_mult", type=int, default=4, help="ema history length in units of n")
        p.add_argument("--n_fresh", type=int, default=48, help="fresh blocks for the cross-step fit of the scalars")
        p.add_argument("--full", action="store_true", help="also solve the d x d oracle eigenvalue map")
        p.add_argument("--seeds", type=int, default=1)
        p.add_argument("--iters", type=int, default=300)
        p.add_argument("--modes", type=lambda s: s.split(","), default=["cross", "umvu"])
        p.add_argument("--noise", default="gauss", choices=["gauss", "blockscale"])
        p.add_argument("--sigma", type=float, default=1.0, help="log-std of the block scale")
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--out", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    {"spiked": run_spiked, "fit": run_fit, "check": run_check}[a.cmd](a)


if __name__ == "__main__":
    main()
