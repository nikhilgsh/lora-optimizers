"""Toy check of the linearized conditioned-polar noisy quadratic model (previews/linearized_polar_nqm.md).

Problem: nb independent factor-like blocks W (r x d), loss 1/2 <W, G_r W G_d>, per-example gradient noise isotropic with
variance c0 per coordinate (so the curvature-to-noise ratio (λ_r λ_d)^2 / c0 is heterogeneous), minibatch noise
sqrt(c0/B) Z. Optimizer (the real one, msign by SVD):

    m <- mu m + (1-mu) g ;  q = om m + (1-om) g ;  D = L msign(L q R) R ;  D <- sqrt(r) D / ||D||_F ;  W <- W - eta_t D

with fixed conditioners L = G_r^{-p}, R = G_d^{-p}, p in {0, 1/4, 1/2}.

Linearized model: P = c K P0 K, K = R (x) L, P0 = D msign at L q R (nlalib.polar), c = sqrt(r)/||L msign(LqR) R||_F
frozen; per-mode stability needs eta h < a_crit(mu, om) = 2(1+mu)/(1+mu-2 om mu) for every eigenvalue h of
H~ = P^1/2 G P^1/2 (same nonzero spectrum as P G).

Parts:
  check  : a_crit formula vs the spectral radius of the 2x2 companion matrix.
  lyap   : constant-lr runs; top Lyapunov exponent of two synchronously coupled copies (same noise) vs the predicted
           ratio eta * lambda_1(H~) / a_crit measured along the trajectory (frozen scalar c, and full Jacobian incl. the
           Frobenius-normalization projection).
  sweep  : linear-decay-to-zero runs at a fixed sample budget N, lr grid per batch size; tuned loss, tuned lr, and the
           ratio eta_t lambda_1(H~)/a_crit at the tuned lr.

    python scripts/diag/linearized_polar_nqm.py --out results/linearized_polar_nqm
"""
import argparse
import json
import math
import os
import time

import torch

from nlalib.polar import PolarJacobian

torch.set_num_threads(4)
PS = (0.0, 0.25, 0.5)                       # conditioner powers L = G_r^-p, R = G_d^-p


def a_crit(mu, om):
    return 2*(1 + mu)/(1 + mu - 2*om*mu)


def check_a_crit():
    rows = []
    for mu in (0.0, 0.5, 0.9, 0.95):
        for om in (0.0, 0.5, 0.9, 1.0):
            ac = a_crit(mu, om)

            def rad(a):
                T = torch.tensor([[1 - a*(1 - om*mu), -om*mu], [(1 - mu)*a, mu]], dtype=torch.float64)
                return torch.linalg.eigvals(T).abs().max().item()
            rows.append(dict(mu=mu, om=om, a_crit=ac, rho_at_0p99=rad(0.99*ac), rho_at_1p01=rad(1.01*ac)))
    return rows


def make_problem(nseed, nb, r, d, dtype, seed=0, init="isotropic"):
    g = torch.Generator().manual_seed(seed)

    def orth(n):
        Q, _ = torch.linalg.qr(torch.randn(nseed, nb, n, n, generator=g, dtype=dtype))
        return Q
    Ur, Ud = orth(r), orth(d)
    lr_ = torch.logspace(0, -1, r, dtype=dtype)
    ld = torch.arange(1, d + 1, dtype=dtype)**-1.0
    Gr, Gd = (Ur*lr_) @ Ur.mT, (Ud*ld) @ Ud.mT
    Z0 = torch.randn(nseed, nb, r, d, generator=g, dtype=dtype)
    if init == "equal_loss":                 # mode (i,j) starts at loss 1/2: amplitude (λ_r,i λ_d,j)^-1/2
        Z0 = Z0/(lr_[:, None]*ld[None, :]).sqrt()
    W0 = Ur @ Z0 @ Ud.mT
    Ls = torch.stack([(Ur*lr_**-p) @ Ur.mT for p in PS])          # (Cn, S, nb, r, r)
    Rs = torch.stack([(Ud*ld**-p) @ Ud.mT for p in PS])
    # cell layout (Cn, E, S, nb, ., .)
    return dict(Gr=Gr[None, None], Gd=Gd[None, None], W0=W0[None, None], L=Ls[:, None], R=Rs[:, None], r=r, d=d)


def direction(q, L, R, r):
    U, S, Vh = torch.linalg.svd(L @ q @ R, full_matrices=False)
    D = L @ (U @ Vh) @ R
    return D*(math.sqrt(r)/D.norm(dim=(-2, -1), keepdim=True))


def loss(W, pr):
    return 0.5*(W*(pr["Gr"] @ W @ pr["Gd"])).sum(dim=(-3, -2, -1))


def top_eig(q, pr, iters=80, full=False, gen=None):
    """lambda_1 of the frozen-scalar P G (full=False) or of the full Jacobian J G incl. the projection (full=True),
    per cell (max over blocks), by power iteration on the block-diagonal operator."""
    L, R, Gr, Gd, r = pr["L"], pr["R"], pr["Gr"], pr["Gd"], pr["r"]
    X = L @ q @ R
    pj = PolarJacobian(X, damping=1e-9, relative=True)
    Psi = L @ (pj.U @ pj.V.mT) @ R
    nrm = Psi.norm(dim=(-2, -1), keepdim=True)
    c = math.sqrt(r)/nrm
    psih = Psi/nrm

    def KGK(v):
        return L @ (Gr @ (L @ v @ R) @ Gd) @ R

    if not full:
        def op(v):
            return c*pj.apply(KGK(pj.apply(v, 0.5)), 0.5)
    else:
        def op(v):                       # J G v, J[E] = c (I - psih psih^T) L P0[L E R] R
            u = L @ pj.apply(L @ (Gr @ v @ Gd) @ R, 1.0) @ R
            u = u - psih*(psih*u).sum(dim=(-2, -1), keepdim=True)
            return c*u
    v = torch.randn(q.shape, generator=gen, dtype=q.dtype)
    for _ in range(iters):
        w = op(v)
        lam = w.norm(dim=(-2, -1))/v.norm(dim=(-2, -1))
        v = w/w.norm(dim=(-2, -1), keepdim=True)
    return lam.amax(dim=-1)                # max over blocks -> (Cn, E, S)


def run(pr, etas, B, T, mu, om, c0, decay, nseed, gen, lyap_after=None, eig_steps=(), eps=1e-8):
    """etas: (Cn, E) tensor. Returns final loss (Cn,E,S), eig records, Lyapunov exponent (if lyap_after)."""
    eta = etas[:, :, None, None, None, None]
    shape = (etas.shape[0], etas.shape[1], nseed) + pr["W0"].shape[-3:]
    W = pr["W0"].expand(shape).clone()
    m = torch.zeros_like(W)
    W2 = m2 = None
    logg = torch.zeros(shape[:3], dtype=W.dtype)
    eigs = {}
    nm = 0
    for t in range(T):
        f = (1 - t/T) if decay else 1.0
        Z = torch.randn((1, 1, nseed) + shape[3:], generator=gen, dtype=W.dtype)
        g = pr["Gr"] @ W @ pr["Gd"] + math.sqrt(c0/B)*Z
        m = mu*m + (1 - mu)*g
        q = om*m + (1 - om)*g
        if t in eig_steps:
            eigs[t] = dict(eta_t=(etas*f), lam=top_eig(q, pr, gen=gen),
                           lam_full=top_eig(q, pr, full=True, gen=gen) if lyap_after is not None else None)
        W_new = W - eta*f*direction(q, pr["L"], pr["R"], pr["r"])
        if lyap_after is not None and t >= lyap_after:
            if W2 is None:
                dW = torch.randn(shape, generator=gen, dtype=W.dtype)
                s = dW.flatten(3).norm(dim=-1)[..., None, None, None]
                W2, m2 = W_new + eps*dW/s, m.clone()     # aligned with the post-step state
            else:
                g2 = pr["Gr"] @ W2 @ pr["Gd"] + math.sqrt(c0/B)*Z
                m2 = mu*m2 + (1 - mu)*g2
                q2 = om*m2 + (1 - om)*g2
                W2 = W2 - eta*f*direction(q2, pr["L"], pr["R"], pr["r"])
                dW, dm = W2 - W_new, m2 - m
                sep = torch.sqrt(dW.flatten(3).pow(2).sum(-1) + dm.flatten(3).pow(2).sum(-1))
                logg += torch.log(sep/eps)
                nm += 1
                sc = (eps/sep)[..., None, None, None]
                W2, m2 = W_new + dW*sc, m + dm*sc
        W = W_new
    out = dict(loss=loss(W, pr), eigs=eigs)
    if lyap_after is not None:
        out["gamma"] = logg/max(nm, 1)
    return out


def part_lyap(args, Bs=(1, 64)):
    dt = torch.float64
    nseed = 3
    pr = make_problem(nseed, args.nb, args.r, args.d, dt, seed=1)
    gen = torch.Generator().manual_seed(11)
    ac = a_crit(args.mu, args.om)
    res = []
    for B in Bs:
        # pilot: lambda_1 at a small lr to place the grid around the predicted threshold
        pil = run(pr, torch.full((len(PS), 1), 1e-3, dtype=dt), B, 300, args.mu, args.om, args.c0, False, nseed, gen,
                  eig_steps=(299,))
        lam0 = pil["eigs"][299]["lam"].median(dim=-1).values[:, 0]          # (Cn,)
        mult = torch.logspace(math.log10(0.1), math.log10(10), 13, dtype=dt)
        etas = (ac/lam0)[:, None]*mult[None, :]
        Tw, K = 400, 400
        o = run(pr, etas, B, Tw + K, args.mu, args.om, args.c0, False, nseed, gen, lyap_after=Tw,
                eig_steps=tuple(range(Tw, Tw + K, 50)))
        ratio = torch.stack([e["eta_t"][..., None]*e["lam"] for e in o["eigs"].values()]).median(0).values/ac
        ratio_full = torch.stack([e["eta_t"][..., None]*e["lam_full"] for e in o["eigs"].values()]).median(0).values/ac
        for ci, p in enumerate(PS):
            for ei in range(len(mult)):
                res.append(dict(B=B, p=p, eta=etas[ci, ei].item(), ratio_frozen=ratio[ci, ei].median().item(),
                                ratio_full=ratio_full[ci, ei].median().item(),
                                gamma=o["gamma"][ci, ei].median().item(),
                                loss=o["loss"][ci, ei].mean().item()))
    return res


def part_sweep(args):
    Bs = tuple(int(b) for b in args.Bs.split(","))
    dt = torch.float32
    nseed = 6
    pr = make_problem(nseed, args.nb, args.r, args.d, dt, seed=2, init=args.init)
    gen = torch.Generator().manual_seed(22)
    ac = a_crit(args.mu, args.om)
    etas1 = torch.logspace(args.eta_lo, args.eta_hi, 21, dtype=dt)
    res = []
    for B in Bs:
        T = args.N//B
        t0 = time.time()
        te = max(1, int(0.1*T))
        o = run(pr, etas1[None, :].expand(len(PS), -1).contiguous(), B, T, args.mu, args.om, args.c0, True, nseed,
                gen, eig_steps=(te,))
        Lm = o["loss"].mean(-1)                              # (Cn, E)
        e = o["eigs"][te]
        ratio = (e["eta_t"][..., None]*e["lam"]).median(-1).values/ac
        for ci, p in enumerate(PS):
            k = int(Lm[ci].argmin())
            # parabolic interpolation of the tuned lr in log eta
            if 0 < k < len(etas1) - 1:
                y = Lm[ci, k - 1:k + 2].log()
                den = (y[0] - 2*y[1] + y[2]).item()
                off = 0.5*(y[0] - y[2]).item()/den if den > 0 else 0.0
                log_eta = math.log(etas1[k].item()) + off*math.log(etas1[1].item()/etas1[0].item())
            else:
                log_eta = math.log(etas1[k].item())
            res.append(dict(B=B, T=T, p=p, tuned_loss=Lm[ci, k].item(), tuned_eta=math.exp(log_eta),
                            grid_edge=bool(k in (0, len(etas1) - 1)), ratio_at_tuned=ratio[ci, k].item(),
                            ratio_curve=ratio[ci].tolist(), loss_curve=Lm[ci].tolist()))
        print(f"  sweep B={B} T={T} {time.time() - t0:.1f}s", flush=True)
    return dict(etas=etas1.tolist(), rows=res)


# ----------------------------------------------------------------------------------------------------------------
# calib: what step-based measurements read at the stability edge (coordinator follow-up)
NS_COEF = (3.4445, -4.7750, 2.0315)          # Muon's quintic Newton-Schulz coefficients


def ns_polar(X, steps):
    """Polynomial polar approximation: Frobenius-normalize, then `steps` quintic Newton-Schulz iterations. Its
    derivative is bounded (unlike the ideal msign, whose Jacobian has eigenvalues 1/sigma on the complement)."""
    a, b, c = NS_COEF
    Y = X/(X.norm(dim=(-2, -1), keepdim=True) + 1e-30)
    for _ in range(steps):
        A = Y @ Y.mT
        Y = a*Y + (b*A + c*(A @ A)) @ Y
    return Y


def polar_map(X, kind):
    if kind == "svd":
        U, S, Vh = torch.linalg.svd(X, full_matrices=False)
        return U @ Vh
    return ns_polar(X, int(kind[2:]))


def direction_k(q, L, R, r, kind):
    D = L @ polar_map(L @ q @ R, kind) @ R
    return D*(math.sqrt(r)/D.norm(dim=(-2, -1), keepdim=True))


def lam1_PG(q, pr, kind, iters=60, gen=None):
    """Dominant eigenvalue (power iteration, |lambda|) of P G with P = c K J K frozen at q: J = ideal D msign
    (kind='ideal', nlalib closed form, damping 1e-3 sigma_max) or the Jacobian of the NS map (kind='nsK', autodiff
    jvp). Max over blocks -> per cell."""
    L, R, Gr, Gd, r = pr["L"], pr["R"], pr["Gr"], pr["Gd"], pr["r"]
    X = L @ q @ R
    if kind == "ideal":
        pj = PolarJacobian(X, damping=1e-3, relative=True)
        Psi = L @ (pj.U @ pj.V.mT) @ R

        def J(E):
            return pj.apply(E, 1.0)
    else:
        k = int(kind[2:])
        Psi = L @ ns_polar(X, k) @ R

        def J(E):
            return torch.func.jvp(lambda Z: ns_polar(Z, k), (X,), (E,))[1]
    c = math.sqrt(r)/Psi.norm(dim=(-2, -1), keepdim=True)

    def op(v):
        return c*(L @ J(L @ (Gr @ v @ Gd) @ R) @ R)
    v = torch.randn(q.shape, generator=gen, dtype=q.dtype)
    lam = None
    for _ in range(iters):
        w = op(v)
        lam = w.norm(dim=(-2, -1))/v.norm(dim=(-2, -1))
        v = w/(w.norm(dim=(-2, -1), keepdim=True) + 1e-300)
    return lam.amax(dim=-1)


def step_reads(W, s, pr):
    """Along the applied step s (W_new = W - s), on the noise-free loss: c_dir = 2 s.g / s^T G s, and c_crit = smallest
    c > 0 with L(W - c s) > L(W) found by line search (exponential then bisection). Per (cell, block-summed)."""
    g = pr["Gr"] @ W @ pr["Gd"]
    sg = (s*g).sum(dim=(-3, -2, -1))
    sGs = (s*(pr["Gr"] @ s @ pr["Gd"])).sum(dim=(-3, -2, -1))
    cdir = 2*sg/sGs
    L0 = loss(W, pr)

    def up(cm):
        return loss(W - cm[..., None, None, None]*s, pr) > L0
    lo = torch.zeros_like(L0)
    hi = torch.full_like(L0, 1/64)
    for _ in range(24):                              # grow hi until the loss rises
        u = up(hi)
        lo = torch.where(u, lo, hi)
        hi = torch.where(u, hi, hi*2)
    for _ in range(30):
        mid = 0.5*(lo + hi)
        u = up(mid)
        hi = torch.where(u, mid, hi)
        lo = torch.where(u, lo, mid)
    ccrit = torch.where(up(torch.full_like(L0, 1e-9)), torch.zeros_like(L0), hi)
    return cdir, ccrit, sg


def run_calib(pr, etas, B, mu, om, c0, nseed, gen, kind, Tw=300, K=300, eps=1e-8, eig_every=100, read_every=10):
    dt = pr["W0"].dtype
    eta = etas[:, :, None, None, None, None]
    shape = (etas.shape[0], etas.shape[1], nseed) + pr["W0"].shape[-3:]
    W = pr["W0"].expand(shape).clone()
    m = torch.zeros_like(W)
    W2 = m2 = None
    logg = torch.zeros(shape[:3], dtype=dt)
    nm = 0
    reads = dict(cdir=[], ccrit=[], uphill=[], ra=[], rb=[])
    for t in range(Tw + K):
        Z = torch.randn((1, 1, nseed) + shape[3:], generator=gen, dtype=dt)
        g = pr["Gr"] @ W @ pr["Gd"] + math.sqrt(c0/B)*Z
        m = mu*m + (1 - mu)*g
        q = om*m + (1 - om)*g
        s = eta*direction_k(q, pr["L"], pr["R"], pr["r"], kind)
        if t >= Tw and (t - Tw) % read_every == 0:
            cd, cc, sg = step_reads(W, s, pr)
            reads["cdir"].append(cd); reads["ccrit"].append(cc); reads["uphill"].append((sg <= 0).to(dt))
        if t >= Tw and (t - Tw) % eig_every == 0:
            reads["ra"].append(etas[..., None]*lam1_PG(q, pr, "ideal", gen=gen))
            if kind != "svd":
                reads["rb"].append(etas[..., None]*lam1_PG(q, pr, kind, gen=gen))
        W_new = W - s
        if t >= Tw:
            if W2 is None:
                dW = torch.randn(shape, generator=gen, dtype=dt)
                W2, m2 = W_new + eps*dW/dW.flatten(3).norm(dim=-1)[..., None, None, None], m.clone()
            else:
                g2 = pr["Gr"] @ W2 @ pr["Gd"] + math.sqrt(c0/B)*Z
                m2 = mu*m2 + (1 - mu)*g2
                q2 = om*m2 + (1 - om)*g2
                W2 = W2 - eta*direction_k(q2, pr["L"], pr["R"], pr["r"], kind)
                dW, dm = W2 - W_new, m2 - m
                sep = torch.sqrt(dW.flatten(3).pow(2).sum(-1) + dm.flatten(3).pow(2).sum(-1))
                logg += torch.log(sep/eps)
                nm += 1
                sc = (eps/sep)[..., None, None, None]
                W2, m2 = W_new + dW*sc, m + dm*sc
        W = W_new
    out = dict(gamma=logg/max(nm, 1), loss=loss(W, pr))
    st = {k: torch.stack(v) for k, v in reads.items() if v}      # (n_reads, Cn, E, S)
    cd = st["cdir"]
    downhill = st["uphill"] < 0.5
    out["cdir_med"] = torch.nanmedian(torch.where(downhill, cd, torch.full_like(cd, float("nan"))), dim=0).values
    out["ccrit_med"] = torch.nanmedian(torch.where(downhill, st["ccrit"], torch.full_like(cd, float("nan"))), dim=0).values
    out["uphill_frac"] = st["uphill"].mean(0)
    out["ra"] = st["ra"].median(0).values
    out["rb"] = st["rb"].median(0).values if "rb" in st else None
    out["ccrit_vs_cdir"] = (torch.where(downhill, (st["ccrit"] - cd).abs()/cd.abs(), torch.zeros_like(cd))).amax()
    return out


def part_calib(args):
    dt = torch.float64
    nseed = 3
    pr = make_problem(nseed, args.nb, args.r, args.d, dt, seed=1)
    rows = []
    mult = torch.logspace(-1.5, 1.5, 13, dtype=dt)
    for kind in ("svd", "ns5", "ns8"):
        for mu, om in ((0.9, 0.9), (0.9, 1.0)):
            ac = a_crit(mu, om)
            for B in (1, 64):
                gen = torch.Generator().manual_seed(7)
                # grid centre: frozen ideal-linearization threshold at a low-lr state of the same optimizer
                pil = run(pr, torch.full((len(PS), 1), 1e-3, dtype=dt), B, 300, mu, om, args.c0, False, nseed, gen,
                          eig_steps=(299,))
                lam0 = pil["eigs"][299]["lam"].median(dim=-1).values[:, 0]
                etas = (ac/lam0)[:, None]*mult[None, :]
                t0 = time.time()
                o = run_calib(pr, etas, B, mu, om, args.c0, nseed, gen, kind)
                for ci, p in enumerate(PS):
                    for ei in range(len(mult)):
                        med = lambda x: x[ci, ei].median().item()
                        rows.append(dict(kind=kind, mu=mu, om=om, a_crit=ac, B=B, p=p, eta=etas[ci, ei].item(),
                                         gamma=med(o["gamma"]), loss=o["loss"][ci, ei].mean().item(),
                                         cdir=med(o["cdir_med"]), ccrit=med(o["ccrit_med"]),
                                         uphill=o["uphill_frac"][ci, ei].mean().item(),
                                         ra=med(o["ra"])/ac, rb=(med(o["rb"])/ac if o["rb"] is not None else None)))
                print(f"  calib {kind} mu={mu} om={om} B={B} {time.time() - t0:.1f}s  max|ccrit-cdir|/cdir="
                      f"{o['ccrit_vs_cdir'].item():.2e}", flush=True)
    return rows


# ----------------------------------------------------------------------------------------------------------------
# spectral: per-direction step components vs the noise bulk (Marchenko-Pastur edge, BBP detection), and which
# directions carry the top preconditioned-curvature mode at the stability edge.
def gamma_q(mu, om):
    """Noise standard-deviation factor of the Nesterov input q relative to one minibatch gradient (stationary, iid)."""
    return math.sqrt((om*mu)**2*(1 - mu)/(1 + mu) + (1 - om*mu)**2)


def tuned_state(pr, p_idx, eta, B, T, frac, mu, om, c0, nseed, gen, kind="svd"):
    """Run the linear-decay schedule (all conditioners, lr eta for conditioner p_idx's row) to fraction `frac`."""
    etas = torch.full((len(PS), 1), eta, dtype=pr["W0"].dtype)
    shape = (len(PS), 1, nseed) + pr["W0"].shape[-3:]
    W = pr["W0"].expand(shape).clone()
    m = torch.zeros_like(W)
    for t in range(int(frac*T)):
        Z = torch.randn((1, 1, nseed) + shape[3:], generator=gen, dtype=W.dtype)
        g = pr["Gr"] @ W @ pr["Gd"] + math.sqrt(c0/B)*Z
        m = mu*m + (1 - mu)*g
        q = om*m + (1 - om)*g
        W = W - etas[:, :, None, None, None, None]*(1 - t/T)*direction_k(q, pr["L"], pr["R"], pr["r"], kind)
    return W


def spectral_components(pr, W, Bs, mu, om, nmc, gen):
    """For each conditioner and batch: signal singular values s_k of L gbar R, step components
    c_k = E<u_k, msign(L q_B R) v_k> with q_B = gbar + gamma xi/sqrt(B) (xi per-example noise, var 1/entry),
    empirical noise edge (top singular value of the noise part), detected count, and the BBP prediction (valid
    for isotropic conditioned noise, i.e. p = 0 here)."""
    r, d = pr["r"], pr["d"]
    gam = gamma_q(mu, om)
    gbar = pr["Gr"] @ W @ pr["Gd"]                                  # (Cn, 1, S, nb, r, d)
    Xbar = pr["L"] @ gbar @ pr["R"]
    U, sk, Vh = torch.linalg.svd(Xbar, full_matrices=False)
    rows = []
    for B in Bs:
        nu = gam**2/B                                                # per-entry noise variance of q (p = 0)
        comp = torch.zeros_like(sk)
        ndet = torch.zeros(sk.shape[:-1], dtype=sk.dtype)
        edge = torch.zeros(sk.shape[:-1], dtype=sk.dtype)
        top = torch.zeros(sk.shape[:-1], dtype=sk.dtype)
        for _ in range(nmc):
            xi = torch.randn(gbar.shape, generator=gen, dtype=gbar.dtype)
            N = pr["L"] @ (gam*xi/math.sqrt(B)) @ pr["R"]
            X = Xbar + N
            Ux, Sx, Vxh = torch.linalg.svd(X, full_matrices=False)
            Pm = Ux @ Vxh
            comp += torch.einsum("...ik,...ij,...jk->...k", U, Pm, Vh.mT)
            e_n = torch.linalg.svdvals(N)[..., 0]
            edge += e_n
            top += Sx[..., 0]
            ndet += (Sx > e_n[..., None]).sum(-1).to(sk.dtype)
        comp /= nmc; edge /= nmc; ndet /= nmc; top /= nmc
        s_c = math.sqrt(nu)*(r*d)**0.25                              # BBP detection threshold (isotropic noise)
        ndet_pred = (sk > s_c).sum(-1).to(sk.dtype)
        theta = sk[..., 0]/math.sqrt(nu*d)
        cc = r/d
        top_pred = torch.where(theta > cc**0.25, math.sqrt(nu*d)*torch.sqrt((1 + theta**2)*(cc + theta**2))/theta,
                               torch.full_like(theta, math.sqrt(nu)*(math.sqrt(r) + math.sqrt(d))))
        rows.append(dict(B=B, sk=sk, comp=comp, ndet=ndet, ndet_pred=ndet_pred, edge=edge,
                         edge_pred=math.sqrt(nu)*(math.sqrt(r) + math.sqrt(d)), top=top, top_pred=top_pred))
    return rows


def top_mode_split(pr, q, ci, si=0, bi=0):
    """Explicit H~ = c P0^1/2 KGK P0^1/2 for one block; returns the top eigenvalue, the fraction of its eigenvector
    on P0's complement subspace E(I - V V^T), and the gain-weighted sigma location of that weight."""
    r, d = pr["r"], pr["d"]
    L, R = pr["L"][ci, 0, si, bi], pr["R"][ci, 0, si, bi]
    Gr, Gd = pr["Gr"][0, 0, si, bi], pr["Gd"][0, 0, si, bi]
    X = L @ q @ R
    n = r*d
    basis = torch.eye(n, dtype=X.dtype).reshape(n, r, d)
    pj = PolarJacobian(X.expand(n, r, d).contiguous(), damping=1e-12, relative=True)
    P0h = pj.apply(basis, 0.5).reshape(n, n).T
    KGK = (L @ (Gr @ (L @ basis @ R) @ Gd) @ R).reshape(n, n).T
    Psi = L @ (pj.U[0] @ pj.V[0].mT) @ R
    c = math.sqrt(r)/Psi.norm()
    M = c*P0h @ KGK @ P0h
    M = 0.5*(M + M.T)
    ev, evec = torch.linalg.eigh(M)
    e = evec[:, -1].reshape(r, d)
    V = pj.V[0]
    S = pj.S[0]
    comp = e - e @ V @ V.mT                                          # complement part (wide X: U is complete)
    frac_comp = comp.pow(2).sum().item()
    # distribution of the complement weight over singular index j: || u_j^T comp ||^2
    wj = (pj.U[0].mT @ comp).pow(2).sum(-1)
    jmean = (wj*torch.arange(r, dtype=wj.dtype)).sum()/wj.sum().clamp_min(1e-300)
    return dict(lam=ev[-1].item(), frac_complement=frac_comp, comp_weight_by_j=(wj/wj.sum()).tolist(),
                sigma=(S/S[0]).tolist(), jmean=jmean.item())


def part_spectral(args):
    dt = torch.float64
    nseed = 3
    pr = make_problem(nseed, args.nb, args.r, args.d, dt, seed=2)
    gen = torch.Generator().manual_seed(9)
    mu, om = args.mu, args.om
    out = dict(gamma_q=gamma_q(mu, om))
    sw = json.load(open(os.path.join(args.out, "sweep_isotropic.json")))["sweep"]["rows"]
    eta32 = {r["p"]: r["tuned_eta"] for r in sw if r["B"] == 32}
    Bs = (1, 4, 16, 64, 256, 1024, 4096, 16384)
    states = dict(start=pr["W0"].expand((len(PS), 1, nseed) + pr["W0"].shape[-3:]).clone(),
                  mid=tuned_state(pr, 0, eta32[0.0], 32, 256, 0.5, mu, om, args.c0, nseed, gen))
    out["components"] = {}
    for name, W in states.items():
        rows = spectral_components(pr, W, Bs, mu, om, nmc=48, gen=gen)
        out["components"][name] = [dict(B=row["B"], sk=row["sk"].median(-2).values.median(-2).values[:, 0].tolist(),
                                        comp=row["comp"].median(-2).values.median(-2).values[:, 0].tolist(),
                                        ndet=row["ndet"].median(-1).values.median(-1).values[:, 0].tolist(),
                                        ndet_pred=row["ndet_pred"].median(-1).values.median(-1).values[:, 0].tolist(),
                                        edge=row["edge"].median(-1).values.median(-1).values[:, 0].tolist(),
                                        edge_pred=row["edge_pred"],
                                        top=row["top"].median(-1).values.median(-1).values[:, 0].tolist(),
                                        top_pred=row["top_pred"].median(-1).values.median(-1).values[:, 0].tolist())
                                   for row in rows]
    # which directions carry the top H~ mode: constant-lr states just above the calibrated onset (svd, mu=om=0.9)
    cal = json.load(open(os.path.join(args.out, "calib.json")))["calib"]
    picks = []
    for p in PS:
        for B in (1, 64):
            g = sorted([c for c in cal if c["kind"] == "svd" and c["om"] == om and c["B"] == B and c["p"] == p],
                       key=lambda c: c["eta"])
            k = next((i for i, c in enumerate(g) if c["gamma"] > 0), None)
            k = k if k is not None else max(range(len(g)), key=lambda i: g[i]["ra"])
            picks.append((p, B, g[max(k - 3, 0)]["eta"], "below"))
            picks.append((p, B, g[k]["eta"], "onset"))
    pr1 = make_problem(1, args.nb, args.r, args.d, dt, seed=1)
    out["top_mode"] = []
    for p, B, eta, tag in picks:
        ci = PS.index(p)
        etas = torch.full((len(PS), 1), eta, dtype=dt)
        W = pr1["W0"].expand((len(PS), 1, 1) + pr1["W0"].shape[-3:]).clone()
        m = torch.zeros_like(W)
        gg = torch.Generator().manual_seed(13)
        for t in range(400):
            Z = torch.randn((1, 1, 1) + W.shape[3:], generator=gg, dtype=dt)
            g = pr1["Gr"] @ W @ pr1["Gd"] + math.sqrt(args.c0/B)*Z
            m = mu*m + (1 - mu)*g
            q = om*m + (1 - om)*g
            W = W - etas[:, :, None, None, None, None]*direction_k(q, pr1["L"], pr1["R"], pr1["r"], "svd")
        best = None
        for bi in range(args.nb):
            res = top_mode_split(pr1, q[ci, 0, 0, bi], ci, 0, bi)
            if best is None or res["lam"] > best["lam"]:
                best = res
        out["top_mode"].append(dict(p=p, B=B, eta=eta, tag=tag, ratio=eta*best["lam"]/a_crit(mu, om), **best))
    return out


# ----------------------------------------------------------------------------------------------------------------
# longsweep: (1) long-horizon linear-decay sweeps (Corollary 11 / A4 check) and (2) Rule D: conditioners refit from
# the expected minibatch second moment at each batch size, against the same construction with the noise term frozen
# at a reference batch B0.
MODES = ("fixed_p0", "fixed_p0.5", "refit_p0.25", "refitB0_p0.25", "refit_p0.5", "refitB0_p0.5")


def _inv_pow(S, p, damp=1e-4):
    ev, U = torch.linalg.eigh(S)
    ev = ev.clamp_min(0)
    ev = ev/ev[..., -1:].clamp_min(1e-300) + damp
    return (U*ev[..., None, :]**(-p)) @ U.mT


def run_long(pr, modes, etas, B, T, mu, om, c0, nseed, gen, B0=32, beta=0.99, refresh=10, read_frac=0.5):
    """Linear decay to 0 over T steps. Conditioner per mode: fixed curvature powers (fixed_p*), or refit every
    `refresh` steps from the expected minibatch second moment S_r = EMA(gbar gbar^T)/d + (c0/Bs) I,
    S_d = EMA(gbar^T gbar)/r + (c0/Bs) I with Bs = B (refit) or B0 (refitB0); L = S_r^-p, R = S_d^-p (relative damping
    1e-4). At `read_frac` of the run it reads, per side, the statistic's noise fraction at batch B along each of its
    eigenvectors, a loss proxy (gradient energy) and the step energy along it."""
    r, d = pr["r"], pr["d"]
    dt = pr["W0"].dtype
    Cn, E = len(modes), etas.shape[-1]
    shape = (Cn, E, nseed) + pr["W0"].shape[-3:]
    W = pr["W0"].expand(shape).clone()
    m = torch.zeros_like(W)
    eta = etas.reshape(1, E, 1, 1, 1, 1)
    fixed_idx = [PS.index(float(md.split("_p")[1])) if md.startswith("fixed") else 0 for md in modes]
    L = torch.stack([pr["L"][i, 0] for i in fixed_idx])[:, None].expand(shape[:-2] + (r, r)).clone()
    R = torch.stack([pr["R"][i, 0] for i in fixed_idx])[:, None].expand(shape[:-2] + (d, d)).clone()
    Sr = torch.zeros(shape[:-2] + (r, r), dtype=dt)
    Sd = torch.zeros(shape[:-2] + (d, d), dtype=dt)
    refit = [md.startswith("refit") for md in modes]
    pw = [float(md.split("_p")[1]) for md in modes]
    Bs = [B0 if md.startswith("refitB0") else B for md in modes]
    reads = {}
    t_read = int(read_frac*T)
    Ir, Id = torch.eye(r, dtype=dt), torch.eye(d, dtype=dt)
    for t in range(T):
        gbar = pr["Gr"] @ W @ pr["Gd"]
        Sr = beta*Sr + (1 - beta)*(gbar @ gbar.mT)/d
        Sd = beta*Sd + (1 - beta)*(gbar.mT @ gbar)/r
        if t % refresh == 0 or t == t_read:
            bc = 1 - beta**(t + 1)
            for ci in range(Cn):
                if not refit[ci]:
                    continue
                Sr_c = Sr[ci]/bc + (c0/Bs[ci])*Ir
                Sd_c = Sd[ci]/bc + (c0/Bs[ci])*Id
                L[ci] = _inv_pow(Sr_c, pw[ci])
                R[ci] = _inv_pow(Sd_c, pw[ci])
                if t == t_read:
                    lam_r, U_r = torch.linalg.eigh(Sr[ci]/bc + (c0/B)*Ir)       # the statistic at the run's own B
                    lam_d, U_d = torch.linalg.eigh(Sd[ci]/bc + (c0/B)*Id)
                    reads[ci] = dict(f_r=(c0/B)/lam_r, f_d=(c0/B)/lam_d,
                                     w_r=(U_r.mT @ gbar[ci]).pow(2).sum(-1), w_d=(gbar[ci] @ U_d).pow(2).sum(-2),
                                     U_r=U_r, U_d=U_d)
        Z = torch.randn((1, 1, nseed) + shape[3:], generator=gen, dtype=dt)
        g = gbar + math.sqrt(c0/B)*Z
        m = mu*m + (1 - mu)*g
        q = om*m + (1 - om)*g
        D = direction(q, L, R, r)
        if t == t_read:
            for ci, rd in reads.items():
                rd["e_r"] = (rd["U_r"].mT @ D[ci]).pow(2).sum(-1)
                rd["e_d"] = (D[ci] @ rd["U_d"]).pow(2).sum(-2)
        W = W - eta*(1 - t/T)*D
    return loss(W, pr).mean(-1), reads


def _tuned(etas, Lm):
    k = int(Lm.argmin())
    if 0 < k < len(etas) - 1:
        y = Lm[k - 1:k + 2].log()
        den = (y[0] - 2*y[1] + y[2]).item()
        off = 0.5*(y[0] - y[2]).item()/den if den > 0 else 0.0
        return math.exp(math.log(etas[k].item()) + off*math.log(etas[1].item()/etas[0].item())), Lm[k].item(), k
    return etas[k].item(), Lm[k].item(), k


def part_longsweep(args):
    dt = torch.float64
    nseed = 3
    pr = make_problem(nseed, args.nb, args.r, args.d, dt, seed=2)
    etas = torch.logspace(args.eta_lo, args.eta_hi, 13, dtype=dt)
    out = []
    plan = [(int(x.split(":")[0]), tuple(int(b) for b in x.split(":")[1].split("/"))) for x in args.long_plan.split(",")]
    for N, Bs in plan:
        for B in Bs:
            gen = torch.Generator().manual_seed(31)
            T = N//B
            t0 = time.time()
            Lm, reads = run_long(pr, MODES, etas, B, T, args.mu, args.om, args.c0, nseed, gen)
            for ci, md in enumerate(MODES):
                te, tl, k = _tuned(etas, Lm[ci])
                row = dict(N=N, B=B, T=T, mode=md, tuned_eta=te, tuned_loss=tl, edge=k in (0, len(etas) - 1),
                           loss_curve=Lm[ci].tolist())
                if ci in reads:
                    rd = reads[ci]
                    for side in ("r", "d"):
                        f, w, e = rd["f_" + side][k], rd["w_" + side][k], rd["e_" + side][k]
                        row["fbar_w_" + side] = ((f*w).sum(-1)/w.sum(-1)).median().item()
                        row["fbar_e_" + side] = ((f*e).sum(-1)/e.sum(-1)).median().item()
                out.append(row)
            print(f"  longsweep N={N} B={B} T={T} {time.time() - t0:.1f}s", flush=True)
    return dict(etas=etas.tolist(), rows=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/linearized_polar_nqm")
    ap.add_argument("--nb", type=int, default=4)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--mu", type=float, default=0.9)
    ap.add_argument("--om", type=float, default=0.9)
    ap.add_argument("--c0", type=float, default=1.0)
    ap.add_argument("--N", type=int, default=8192)
    ap.add_argument("--parts", default="check,lyap,sweep")
    ap.add_argument("--Bs", default="2,8,32,128,512")
    ap.add_argument("--init", default="isotropic", choices=["isotropic", "equal_loss"])
    ap.add_argument("--eta_lo", type=float, default=-4.0)
    ap.add_argument("--eta_hi", type=float, default=1.0)
    ap.add_argument("--tag", default="toy")
    ap.add_argument("--long_plan", default="131072:8/32/128,262144:32/128")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    parts = set(args.parts.split(","))
    out = dict(args=vars(args), a_crit=a_crit(args.mu, args.om))
    t0 = time.time()
    if "check" in parts:
        out["check"] = check_a_crit()
    if "lyap" in parts:
        out["lyap"] = part_lyap(args)
        print(f"lyap done {time.time() - t0:.1f}s", flush=True)
    if "sweep" in parts:
        out["sweep"] = part_sweep(args)
    if "calib" in parts:
        out["calib"] = part_calib(args)
    if "spectral" in parts:
        out["spectral"] = part_spectral(args)
    if "longsweep" in parts:
        out["longsweep"] = part_longsweep(args)
    out["seconds"] = time.time() - t0
    with open(os.path.join(args.out, f"{args.tag}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    lines = [f"a_crit(mu={args.mu}, om={args.om}) = {out['a_crit']:.4f}   total {out['seconds']:.1f}s"]
    if "check" in out:
        lines.append("\n# a_crit vs companion spectral radius (just below / just above)")
        for row in out["check"]:
            lines.append(f"mu={row['mu']:<5} om={row['om']:<4} a_crit={row['a_crit']:8.3f} "
                         f"rho(0.99 a)={row['rho_at_0p99']:.4f} rho(1.01 a)={row['rho_at_1p01']:.4f}")
    if "lyap" in out:
        lines.append("\n# Lyapunov exponent gamma vs eta*lambda1(H~)/a_crit (frozen scalar; full Jacobian)")
        lines.append("B    p     eta        ratio_frozen ratio_full  gamma      loss")
        for row in out["lyap"]:
            lines.append(f"{row['B']:<4} {row['p']:<5} {row['eta']:.3e}  {row['ratio_frozen']:10.3f} "
                         f"{row['ratio_full']:10.3f} {row['gamma']:+.4f}   {row['loss']:.4g}")
    if "sweep" in out:
        lines.append(f"\n# linear-decay sweep, N={args.N} samples; ratio = eta_t lambda1(H~)/a_crit at 10% of the run")
        lines.append("B     T     p     tuned_loss  tuned_eta   edge  ratio_at_tuned")
        for row in out["sweep"]["rows"]:
            lines.append(f"{row['B']:<5} {row['T']:<5} {row['p']:<5} {row['tuned_loss']:.4e}  "
                         f"{row['tuned_eta']:.3e}  {str(row['grid_edge']):5} {row['ratio_at_tuned']:.3f}")
    if "calib" in out:
        lines.append("\n# calib: gamma (Lyapunov), along-step reads, r_a = eta*lam1(ideal PG)/a_crit, r_b = same with NS-map Jacobian")
        lines.append("kind mu  om  B   p     eta        gamma    cdir     ccrit    uphill  r_a       r_b      loss")
        for row in out["calib"]:
            rb = f"{row['rb']:.3g}" if row["rb"] is not None else "-"
            lines.append(f"{row['kind']:<4} {row['mu']:<3} {row['om']:<3} {row['B']:<3} {row['p']:<5} {row['eta']:.3e} "
                         f"{row['gamma']:+.4f} {row['cdir']:8.3g} {row['ccrit']:8.3g} {row['uphill']:.2f}    "
                         f"{row['ra']:<9.3g} {rb:<8} {row['loss']:.4g}")
    if "spectral" in out:
        sp = out["spectral"]
        lines.append(f"\n# spectral (mu={args.mu}, om={args.om}, gamma_q={sp['gamma_q']:.3f}); per conditioner p: "
                     "n_detected (empirical / BBP prediction for isotropic noise), noise edge (emp / MP), top sigma "
                     "(emp / BBP outlier), step components c_k for k = 1, 4, 8")
        for name, rows in sp["components"].items():
            lines.append(f"## state={name}; signal s_k (p=0): " + " ".join(f"{x:.3g}" for x in rows[0]["sk"][0]))
            for row in rows:
                for ci, p in enumerate(PS):
                    ck = row["comp"][ci]
                    lines.append(f"B={row['B']:<6} p={p:<5} ndet {row['ndet'][ci]:.2f}/{row['ndet_pred'][ci]:.0f}  "
                                 f"edge {row['edge'][ci]:.3g}/{row['edge_pred']:.3g}  top {row['top'][ci]:.3g}/"
                                 f"{row['top_pred'][ci]:.3g}  c1 {ck[0]:.3f} c4 {ck[3]:.3f} c8 {ck[7]:.3f}")
        lines.append("\n## top H~ mode: fraction of its eigenvector on P0's complement E(I-VV^T), and the weighted "
                     "singular index j (0 = largest sigma) of that complement weight")
        for row in sp["top_mode"]:
            lines.append(f"p={row['p']:<5} B={row['B']:<3} {row['tag']:<6} eta={row['eta']:.3g} ratio={row['ratio']:.2f} "
                         f"frac_complement={row['frac_complement']:.2f} jmean={row['jmean']:.2f} "
                         f"sigma_j/sigma_1=" + " ".join(f"{x:.2f}" for x in row["sigma"]))
    if "longsweep" in out:
        lines.append("\n# longsweep: tuned loss / tuned eta per mode; Rule D noise fractions at mid-run (loss-proxy and "
                     "step-energy weighted, per side r and d)")
        for row in out["longsweep"]["rows"]:
            extra = ""
            if "fbar_w_r" in row:
                extra = (f"  f_w(r,d)={row['fbar_w_r']:.3f},{row['fbar_w_d']:.3f}  "
                         f"f_e(r,d)={row['fbar_e_r']:.3f},{row['fbar_e_d']:.3f}")
            lines.append(f"N={row['N']:<7} B={row['B']:<4} T={row['T']:<6} {row['mode']:<14} loss={row['tuned_loss']:.5g} "
                         f"eta={row['tuned_eta']:.4g} edge={row['edge']}" + extra)
    txt = "\n".join(lines)
    with open(os.path.join(args.out, f"{args.tag}.txt"), "w") as fh:
        fh.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
