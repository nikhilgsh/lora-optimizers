"""Numerical checks of docs/notes/dside_metric_coherent.md (float64, CPU, d = 40 unless stated).

Family: Y = D^-1/2 R D^-1/2, R = w P + U K^-1 Uᵀ, P = I - U Uᵀ. Criterion Φ(Y; M) = tr(Y M) - log det Y.
Every check compares two independently computed quantities and prints both a pass/fail and the size of the
discrepancy; the last line is DSIDE_COHERENT_OK or DSIDE_COHERENT_FAILED (exit code 1).

    OMP_NUM_THREADS=4 python scripts/diag/check_dside_coherent.py
"""
import itertools
import math
import sys

import torch

torch.set_default_dtype(torch.float64)
OK = True


def check(name, val, tol):
    global OK
    good = bool(val < tol)
    OK = OK and good
    print(f"  {'ok  ' if good else 'FAIL'} {name}: {val:.2e} (< {tol:g})")


def orth(d, k, gen):
    return torch.linalg.qr(torch.randn(d, k, generator=gen)).Q


def f(x):
    return x - 1.0 - torch.log(x)


def core(U, K, w):
    """R = w P + U K^-1 Uᵀ."""
    return w * torch.eye(U.shape[0]) + (U * (1.0 / K - w)) @ U.T


def phi(D, U, K, w, M):
    g = D.rsqrt()
    C = M * g[:, None] * g[None, :]
    R = core(U, K, w)
    return (R * C).sum() - torch.linalg.slogdet(R)[1] + D.log().sum()


def spectra(d, k, gen):
    """Adversarial whitened matrices C (d x d): name -> eigenvalues (ascending)."""
    base = torch.sort(torch.exp(1.2 * torch.randn(d, generator=gen))).values
    ties = base.clone()
    ties[d - 4:] = ties[d - 4]              # four equal top eigenvalues
    ties[3:7] = ties[3]                     # four equal small ones
    flat = torch.cat([torch.ones(d - k), torch.linspace(3.0, 12.0, k)])
    tiny = base.clone()
    tiny[:5] = torch.tensor([1e-6, 1e-5, 1e-4, 1e-3, 1e-2])   # bottom directions carry large KL mass
    return dict(generic=base, ties=ties, flat_bulk=flat, tiny_bottom=tiny)


def scan(lam, k):
    """Exact joint optimum over (retained set, level) among eigenvector subsets: j smallest + k - j largest."""
    d = lam.numel()
    vals = [((d - k) * lam[j:j + d - k].mean().log() - lam[j:j + d - k].log().sum()).item() for j in range(k + 1)]
    j = min(range(k + 1), key=lambda i: vals[i])
    return j, vals[j]


def profiled(U, C, w=None):
    """Φ - Σ log D with (K, w) at their minimizers for this basis (w fixed if given)."""
    d, k = U.shape
    c = ((C @ U) * U).sum(0)
    a = C.diagonal().sum() - c.sum()
    if w is None:
        return c.log().sum() + (d - k) * (a / (d - k)).log() + d
    return w * a - (d - k) * math.log(w) + (1.0 + c.log()).sum()


def stiefel_min(C, k, gen, w=None, starts=12, iters=300):
    """Local minimization of the profiled criterion over orthonormal U from random starts (L-BFGS on X, U = qr(X))."""
    best = math.inf
    for _ in range(starts):
        X = torch.randn(C.shape[0], k, generator=gen).requires_grad_(True)
        opt = torch.optim.LBFGS([X], lr=0.5, max_iter=iters, tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            v = profiled(torch.linalg.qr(X).Q, C, w)
            v.backward()
            return v

        opt.step(closure)
        best = min(best, profiled(torch.linalg.qr(X.detach()).Q, C, w).item())
    return best


def solve_diag(R, M, t0=None, iters=200):
    """Unique minimizer over g = D^-1/2 of gᵀ(R∘M)g - 2 Σ log g_j (damped Newton in t = log g)."""
    A = R * M
    t = -0.5 * A.diagonal().log() if t0 is None else t0.clone()
    F = lambda t: (t.exp() @ A @ t.exp()) - 2.0 * t.sum()
    for _ in range(iters):
        g = t.exp()
        grad = 2.0 * g * (A @ g) - 2.0
        if grad.abs().max() < 1e-13:
            break
        H = 2.0 * g[:, None] * A * g[None, :] + torch.diag(2.0 * g * (A @ g))
        step = torch.linalg.solve(H, grad)
        s, F0 = 1.0, F(t)
        while not (F(t - s * step) <= F0 - 1e-4 * s * (grad @ step)) and s > 1e-14:
            s *= 0.5
        t = t - s * step
    return (-2.0 * t).exp()                    # D


def main():
    gen = torch.Generator().manual_seed(0)
    d, k = 40, 6
    I = torch.eye(d)

    print("[1] criterion: minimizer, KL identity, unbiasedness, bias of the quadratic plug-in")
    Lt = torch.randn(d, d, generator=gen) / math.sqrt(d) + torch.diag(torch.linspace(0.3, 2.0, d))
    T = Lt @ Lt.T
    Y = (lambda B: B @ B.T + 0.2 * I)(torch.randn(d, d, generator=gen) / math.sqrt(d))
    Phi = lambda Y, M: (Y * M).sum() - torch.linalg.slogdet(Y)[1]
    mu = torch.linalg.eigvals(Y @ T).real
    check("Φ(Y;T) - d - log det T = Σ f(eig(YT))", abs(Phi(Y, T) - d - torch.linalg.slogdet(T)[1] - f(mu).sum()).item(), 1e-9)
    pT = torch.distributions.MultivariateNormal(torch.zeros(d), covariance_matrix=T)
    pY = torch.distributions.MultivariateNormal(torch.zeros(d), precision_matrix=Y)
    zs = pT.sample((200000,))
    lr_ = 2.0 * (pT.log_prob(zs) - pY.log_prob(zs))
    kl2 = (Phi(Y, T) - d - torch.linalg.slogdet(T)[1]).item()
    check("... = 2 KL(N(0,T) || N(0,Y^-1)) by sampling from N(0,T): |Monte Carlo - value| / s.e.", abs(lr_.mean().item() - kl2) / (lr_.std().item() / lr_.numel() ** 0.5), 4.0)
    lr_rev = 2.0 * (pY.log_prob(zr := pY.sample((200000,))) - pT.log_prob(zr))
    check("... and not the reverse KL (4 s.e. / |reverse - value|)", 4.0 * (lr_rev.std().item() / lr_rev.numel() ** 0.5) / abs(lr_rev.mean().item() - kl2), 1.0)
    Ti = torch.linalg.inv(T)
    eps = 0.2 * torch.linalg.eigvalsh(Ti)[0] / (2.0 * math.sqrt(d))          # keeps T^-1 + perturbation positive definite
    worst = min((Phi(Ti + eps * (lambda B: B + B.T)(torch.randn(d, d, generator=gen)), T) - Phi(Ti, T)).item() for _ in range(50))
    check("Φ(T^-1 + perturbation; T) > Φ(T^-1; T) in 50 random directions (min increase must be > 0)", -worst, 0.0)
    n, trials = 60, 4000
    Lc = torch.linalg.cholesky(T)
    lin, quad, cross = [], [], []
    q0 = (Y @ T @ Y @ T).diagonal().sum().item()
    for _ in range(trials):
        Za, Zb = torch.randn(n, d, generator=gen) @ Lc.T, torch.randn(n, d, generator=gen) @ Lc.T
        Ma, Mb = Za.T @ Za / n, Zb.T @ Zb / n
        lin.append((Phi(Y, Ma) - Phi(Y, T)).item())
        quad.append(((Y @ Ma @ Y @ Ma).diagonal().sum() - q0).item())
        cross.append(((Y @ Ma @ Y @ Mb).diagonal().sum() - q0).item())
    lin, quad, cross = torch.tensor(lin), torch.tensor(quad), torch.tensor(cross)
    se = lambda x: x.std().item() / math.sqrt(len(x))
    check("E Φ(Y;M) = Φ(Y;T): |mean| / s.e.", abs(lin.mean().item()) / se(lin), 4.0)
    bias_pred = ((Y * T).sum() ** 2 + q0).item() / n
    check("plug-in tr(YMYM) is biased by [tr(YT)² + tr(YTYT)]/n (Gaussian): |mean - pred| / s.e.", abs(quad.mean().item() - bias_pred) / se(quad), 4.0)
    check("... and that bias is resolved: 4 s.e. / bias", 4.0 * se(quad) / bias_pred, 1.0)
    check("tr(Y M_a Y M_b), independent M_a, M_b, is unbiased: |mean| / s.e.", abs(cross.mean().item()) / se(cross), 4.0)
    dm = []
    for _ in range(trials):
        Za = torch.randn(n, d, generator=gen) @ Lc.T
        Ma = Za.T @ Za / n
        Yd = torch.diag(1.0 / Ma.diagonal())
        dm.append((Phi(Yd, T) - Phi(Yd, Ma)).item())
    dm = torch.tensor(dm)
    check("D = diag M (k = 0): Φ(Y;M) is biased for Φ(Y;T), mean gap 2d/(n-2) (|mean - pred| / s.e.)", abs(dm.mean().item() - 2.0 * d / (n - 2)) / se(dm), 4.0)
    check("... and the bias is resolved (4 s.e. / bias)", 4.0 * se(dm) / (2.0 * d / (n - 2)), 1.0)

    print("[2] Theorem 2(a): weights and level at an arbitrary basis and diagonal")
    for name, lam in spectra(d, k, gen).items():
        V = orth(d, d, gen)
        C = (V * lam) @ V.T
        U = orth(d, k, gen)
        Dg = torch.exp(torch.randn(d, generator=gen))
        Mraw = C * Dg.sqrt()[:, None] * Dg.sqrt()[None, :]
        c = ((C @ U) * U).sum(0)
        ell = (C.diagonal().sum() - c.sum()) / (d - k)
        v0 = phi(Dg, U, c, 1.0 / ell, Mraw)
        worst = min((phi(Dg, U, c * torch.exp(0.3 * torch.randn(k, generator=gen)), (1.0 / ell) * math.exp(0.3 * torch.randn(1, generator=gen).item()), Mraw) - v0).item() for _ in range(200))
        check(f"{name}: K_i = u_iᵀCu_i, 1/w = tr(PC)/(d-k) beat 200 random (K, w) (min increase > 0)", -worst, 0.0)
        check(f"{name}: tr(RC) = d at these weights and level", abs((core(U, c, 1.0 / ell) * C).sum().item() - d), 1e-9)
        check(f"{name}: value = Σ log c_i + (d-k) log ℓ + d + Σ log D", abs((v0 - profiled(U, C) - Dg.log().sum()).item()), 1e-9)

    print("[3] Theorem 2(b, c): directions and selection (fixed D)")
    for name, lam in spectra(d, k, gen).items():
        V = orth(d, d, gen)
        C = (V * lam) @ V.T
        j, _ = scan(lam, k)
        ret = list(range(j)) + list(range(j + d - k, d))
        best = profiled(V[:, ret], C).item()
        tr_viol, rnd = -math.inf, math.inf
        for _ in range(300):
            U = orth(d, k, gen)
            Kr, wr = torch.exp(torch.randn(k, generator=gen)), math.exp(torch.randn(1, generator=gen).item())
            Rr = core(U, Kr, wr)
            gam = torch.sort(torch.cat([torch.full((d - k,), wr), 1.0 / Kr])).values
            tr_viol = max(tr_viol, ((gam * lam.flip(0)).sum() - (Rr * C).sum()).item() / (Rr * C).sum().item())
            rnd = min(rnd, profiled(U, C).item() - best)
        check(f"{name}: tr(RC) >= Σ γ↑ λ↓ for 300 random members (largest relative violation)", tr_viol, 1e-12)
        top_val = profiled(V[:, d - k:], C).item()
        if j > 0:
            check(f"{name}: the scan (retains {j} from the bottom) is strictly below plain top-k", best - top_val, -1e-6)
        else:
            check(f"{name}: the scan is plain top-k", abs(best - top_val), 1e-12)
        ell = lam[j:j + d - k].mean()
        mass = f(lam / ell)
        topm = set(torch.argsort(mass, descending=True)[:k].tolist())
        thr = torch.sort(mass, descending=True).values
        check(f"{name}: retained set = k largest f(λ/ℓ*) (up to ties)", float(not (topm == set(ret) or abs(thr[k - 1] - thr[k]) < 1e-12)), 0.5)
        if name == "flat_bulk":
            check("flat_bulk: the scan retains the k largest eigenvalues", float(j), 0.5)
    gen2 = torch.Generator().manual_seed(1)
    for dd, kk, tag in ((10, 3, "k <= d/2"), (10, 5, "k = d/2"), (10, 7, "k > d/2")):
        gap_enum, gap_opt, gap_w1 = 0.0, math.inf, math.inf
        for trial in range(6):
            lam = torch.sort(torch.exp(1.5 * torch.randn(dd, generator=gen2))).values
            if trial % 2:
                lam[0] = 1e-4
            V = orth(dd, dd, gen2)
            C = (V * lam) @ V.T
            bf = min(profiled(V[:, list(r)], C).item() for r in itertools.combinations(range(dd), kk))
            j, _ = scan(lam, kk)
            sc = profiled(V[:, list(range(j)) + list(range(j + dd - kk, dd))], C).item()
            gap_enum = max(gap_enum, abs(bf - sc))
            gap_opt = min(gap_opt, stiefel_min(C, kk, gen2) - sc)
            # fixed level w = 1 (the current optimizer's block): k largest f(λ)
            idx = torch.argsort(f(lam), descending=True)[:kk]
            gap_w1 = min(gap_w1, stiefel_min(C, kk, gen2, w=1.0) - profiled(V[:, idx], C, 1.0).item())
        check(f"d = {dd}, k = {kk} ({tag}): enumeration over all subsets = scan", gap_enum, 1e-9)
        check(f"d = {dd}, k = {kk} ({tag}): no L-BFGS run over orthonormal U goes below the scan optimum", -gap_opt, 1e-7)
        check(f"d = {dd}, k = {kk} ({tag}): at w = 1 no run goes below the k largest f(λ)", -gap_w1, 1e-7)

    print("[4] Theorem 2(d, e): the diagonal at a fixed core, near-zero diagonal entries, gauge")
    scale = torch.exp(torch.randn(d, generator=gen))
    scale[:3] = torch.tensor([1e-4, 1e-3, 1e-2])
    Z = torch.randn(400, d, generator=gen) @ (torch.randn(d, d, generator=gen) / math.sqrt(d) + I) * scale
    M = Z.T @ Z / 400
    U, K, w = orth(d, k, gen), 0.5 + 3.0 * torch.rand(k, generator=gen), 0.7
    R = core(U, K, w)
    A = R * M
    check("R∘M - λ_min(R) diag(M) is positive semidefinite (convexity in D^-1/2)", -torch.linalg.eigvalsh(A - torch.linalg.eigvalsh(R)[0] * torch.diag(M.diagonal())).min().item() / M.diagonal().max().item(), 1e-9)
    D1 = solve_diag(R, M)
    D2 = solve_diag(R, M, t0=-0.5 * (R * M).diagonal().log() + 1.5 * torch.randn(d, generator=gen))
    Yf = D1.rsqrt()[:, None] * R * D1.rsqrt()[None, :]
    th = D1.log().clone() + 0.5 * torch.randn(d, generator=gen)
    th.requires_grad_(True)
    opt = torch.optim.LBFGS([th], lr=1.0, max_iter=2000, tolerance_grad=1e-13, tolerance_change=1e-16, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        v = phi(th.exp(), U, K, w, M)
        v.backward()
        return v

    opt.step(closure)
    Dl = th.detach().exp()
    Yl = Dl.rsqrt()[:, None] * R * Dl.rsqrt()[None, :]
    check("(Y M)_jj = 1 at the minimizer of Φ over D found by L-BFGS on Φ itself", ((Yl @ M).diagonal() - 1.0).abs().max().item(), 1e-6)
    check("... which is the Newton solution of the convex form", (Dl / D1).log().abs().max().item(), 1e-6)
    check("two starts reach the same D (uniqueness)", ((D1 / D2).log()).abs().max().item(), 1e-8)
    worst = min((phi(D1 * torch.exp(0.2 * torch.randn(d, generator=gen)), U, K, w, M) - phi(D1, U, K, w, M)).item() for _ in range(200))
    check("200 random diagonals are worse (min increase > 0)", -worst, 0.0)
    # eigen-aligned member with K = λ: (YM)_jj - 1 = (C_jj - N_jj)/ℓ, so (d) holds iff diag(Y^-1) = diag(M)
    De = torch.exp(0.5 * torch.randn(d, generator=gen))
    ge = De.rsqrt()
    le, Ve = torch.linalg.eigh(M * ge[:, None] * ge[None, :])
    Ue, Ke, elle = Ve[:, d - k:], le[d - k:], 0.7 * le[:d - k].mean().item()
    Ne = elle * torch.eye(d) + (Ue * (Ke - elle)) @ Ue.T
    Ye = ge[:, None] * core(Ue, Ke, 1.0 / elle) * ge[None, :]
    lhs = (Ye @ M).diagonal() - 1.0
    rhs = (M.diagonal() - De * Ne.diagonal()) / (De * elle)
    check("eigen-aligned member: (YM)_jj - 1 = (M_jj - (Y^-1)_jj) / (ℓ D_j)", (lhs - rhs).abs().max().item(), 1e-9)
    check("... with (Y^-1)_jj = D_j N_jj", (torch.linalg.inv(Ye).diagonal() - De * Ne.diagonal()).abs().max().item() / (De * Ne.diagonal()).max().item(), 1e-9)
    check("... and the identity is not vacuous (1e-3 - max |(YM)_jj - 1|)", 1e-3 - lhs.abs().max().item(), 0.0)
    gd = M.diagonal().rsqrt()
    ld, Vd = torch.linalg.eigh(M * gd[:, None] * gd[None, :])
    Ud, Kd = Vd[:, d - k:], ld[d - k:]
    Yd = gd[:, None] * core(Ud, Kd, 1.0) * gd[None, :]
    check("D = diag M at unit level: (Y^-1)_jj / M_jj = 1 + Σ_i (K_i - 1) U_ji²", (torch.linalg.inv(Yd).diagonal() / M.diagonal() - 1.0 - (Ud.square() * (Kd - 1.0)).sum(1)).abs().max().item(), 1e-8)
    check("k = 0: the minimizer is D/w = diag M", (solve_diag(w * I, M) / w / M.diagonal() - 1.0).abs().max().item(), 1e-9)
    Y1 = D1.rsqrt()[:, None] * core(U, K, w) * D1.rsqrt()[None, :]
    Dp = D1 / w
    Y2 = Dp.rsqrt()[:, None] * core(U, K * w, 1.0) * Dp.rsqrt()[None, :]
    check("gauge: (D, w, K) and (D/w, 1, wK) are the same member", (Y1 - Y2).abs().max().item() / Y1.abs().max().item(), 1e-12)
    # alternating exact block minimizers never raise the criterion; record whether (YM)_jj = 1 is reached jointly
    D = M.diagonal().clone()
    vals = []
    for it in range(60):
        g = D.rsqrt()
        lam, V = torch.linalg.eigh(M * g[:, None] * g[None, :])
        j, _ = scan(lam, k)
        ret = list(range(j)) + list(range(j + d - k, d))
        Ub, Kb, wb = V[:, ret], lam[ret], 1.0 / lam[j:j + d - k].mean()
        vals.append(phi(D, Ub, Kb, wb.item(), M).item())
        D = solve_diag(core(Ub, Kb, wb), M, t0=-0.5 * D.log())
    check("alternating (U, K, w | D) exact minimizers: largest increase of Φ over 60 sweeps", max(b - a for a, b in zip(vals, vals[1:])), 1e-9)
    print(f"       Φ/d along the sweeps: {vals[0] / d:.4f} -> {vals[-1] / d:.4f}; last change {vals[-1] - vals[-2]:.1e} (convergence of the alternation is not proved)")

    print("[5] optimism: exact identities and the first-order formula against Monte Carlo (Gaussian rows, fixed D = I)")
    for name, bulk in (("flat bulk", torch.ones(d - k)), ("sloped bulk", torch.linspace(0.2, 2.4, d - k))):
        lam = torch.cat([bulk, torch.tensor([3.0, 4.0, 5.0, 7.0, 9.0, 12.0])])
        n, trials, nf = 4000, 2500, 500
        sq = lam.sqrt()
        ell = bulk.mean()
        li, lj = lam[d - k:, None], bulk[None, :]
        om = ((lj / ell) * (li - ell) / (li - lj)).sum().item()
        m2 = (bulk.square().mean() / ell ** 2).item()
        pred = 2.0 / n * (k + k * (k - 1) / 2 + m2 + om)
        gaps, ident, decomp, exc_in, exc_id, scale_cf = [], 0.0, 0.0, [], 0.0, []
        for _ in range(trials):
            Zs = torch.randn(n, d, generator=gen) * sq
            Ch = Zs.T @ Zs / n
            lh, Vh = torch.linalg.eigh(Ch)
            Uh, Kh, wh = Vh[:, d - k:], lh[d - k:], 1.0 / lh[:d - k].mean()
            a = (Uh.square() * lam[:, None]).sum(0)             # u_iᵀ C0 u_i, C0 = diag(lam)
            trP0, trPh = lam.sum() - a.sum(), lh[:d - k].sum()
            Rh = core(Uh, Kh, wh)
            gap = ((Rh * (torch.diag(lam) - Ch)).sum()).item()
            gaps.append(gap)
            ident = max(ident, abs(gap - ((Rh.diagonal() * lam).sum().item() - d)))
            delta = Kh - a
            decomp = max(decomp, abs(gap - ((delta * (wh - 1.0 / Kh)).sum() + wh * (lam.sum() - Ch.diagonal().sum())).item()))
            # excess of the in-sample scalars over the best scalars at the same basis, against the population criterion
            best_sc = (a.log().sum() + (d - k) * (trP0 / (d - k)).log() + d).item()
            here = ((Rh.diagonal() * lam).sum() - torch.linalg.slogdet(Rh)[1]).item()
            exc = (f(a / Kh).sum() + (d - k) * f(trP0 / trPh)).item()
            exc_id = max(exc_id, abs(here - best_sc - exc))
            exc_in.append(exc)
            # cross-fitted scalars from nf fresh rows at the same basis
            Zf = torch.randn(nf, d, generator=gen) * sq
            Vf = Zf @ Uh
            Kf = Vf.square().sum(0) / nf
            lf = (Zf.square().sum() / nf - Kf.sum()) / (d - k)
            scale_cf.append(((a / Kf).sum() + trP0 / lf).item() / d)
        gaps, scale_cf = torch.tensor(gaps), torch.tensor(scale_cf)
        check(f"{name}: gap tr(Ŷ(T - M)) = d (held-out scale - 1), exact", ident, 1e-9)
        check(f"{name}: gap = Σ δ_i (ŵ - 1/λ̂_i) + ŵ (tr C0 - tr Ĉ), exact", decomp, 1e-9)
        check(f"{name}: excess of in-sample scalars = Σ f(a_i/K̂_i) + (d-k) f(ℓ(Û)/ℓ̂), exact", exc_id, 1e-9)
        m, s = gaps.mean().item(), se(gaps)
        print(f"       mean gap {m:.4f} ± {s:.4f}; first-order prediction {pred:.4f}; flat-bulk count 2p/n {2.0 / n * (k + k * (k - 1) / 2 + 1 + k * (d - k)):.4f}")
        check(f"{name}: |mean gap - prediction| <= 3 s.e. + 2%", abs(m - pred) - 3 * s - 0.02 * pred, 0.0)
        # terms separately: scalars at the true basis (weights + level), and the true span with its sample eigenbasis
        g_w, g_r = [], []
        E0 = torch.eye(d)[:, d - k:]
        for _ in range(trials):
            Zs = torch.randn(n, d, generator=gen) * sq
            Ch = Zs.T @ Zs / n
            cw = Ch.diagonal()[d - k:]
            g_w.append(((lam[d - k:] / cw).sum() + (d - k) * lam[:d - k].sum() / Ch.diagonal()[:d - k].sum()).item() - d)
            lr2, Vr = torch.linalg.eigh(Ch[d - k:, d - k:])
            ar = (Vr.square() * lam[d - k:, None]).sum(0)
            g_r.append(((ar / lr2).sum() + (d - k) * lam[:d - k].sum() / Ch.diagonal()[:d - k].sum()).item() - d)
        g_w, g_r = torch.tensor(g_w), torch.tensor(g_r)
        p_w, p_r = 2.0 / n * (k + m2), 2.0 / n * (k + k * (k - 1) / 2 + m2)
        check(f"{name}: weights + level terms alone, |mean - 2(k + m2)/n| <= 3 s.e. + 2%", abs(g_w.mean().item() - p_w) - 3 * se(g_w) - 0.02 * p_w, 0.0)
        check(f"{name}: + rotations in the span, |mean - 2(k + k(k-1)/2 + m2)/n| <= 3 s.e. + 2%", abs(g_r.mean().item() - p_r) - 3 * se(g_r) - 0.02 * p_r, 0.0)
        dr = g_r - g_w                                      # paired: the same draws
        check(f"{name}: rotations term alone (paired difference), |mean - k(k-1)/n| <= 3 s.e. + 2%", abs(dr.mean().item() - (p_r - p_w)) - 3 * se(dr) - 0.02 * (p_r - p_w), 0.0)
        check(f"{name}: ... and it is resolved (4 s.e. / its size)", 4 * se(dr) / (p_r - p_w), 1.0)
        if name == "sloped bulk":
            flat = 2.0 / n * (k + k * (k - 1) / 2 + 1 + k * (d - k))
            check("sloped bulk: the Monte Carlo separates the prediction from the flat-bulk count (4 s.e. / |difference|)", 4 * s / abs(pred - flat), 1.0)
        cf_pred = 1.0 + (k * 2.0 / (nf - 2)) / d
        check(f"{name}: cross-fitted scale = 1 + 2k/((n'-2)d) + level term: |mean - pred| <= 4 s.e. + 2e-4", abs(scale_cf.mean().item() - cf_pred) - 4 * se(scale_cf) - 2e-4, 0.0)
        print(f"       held-out scale: in-sample {1 + m / d:.4f}, cross-fitted {scale_cf.mean().item():.4f} (prediction {cf_pred:.4f}); mean excess of in-sample scalars {sum(exc_in) / trials:.4f}")

    # heavy tails: multivariate-t rows with the same covariance (elliptical; fourth moments (ν-2)/(ν-4) times Gaussian)
    nu, n, trials = 5.0, 4000, 1500
    lam = torch.cat([torch.ones(d - k), torch.tensor([3.0, 4.0, 5.0, 7.0, 9.0, 12.0])])
    pred = 2.0 / n * (k + k * (k - 1) / 2 + 1 + k * (d - k))
    gaps = []
    for _ in range(trials):
        chi = torch.distributions.Chi2(nu).sample((n, 1))
        Zs = torch.randn(n, d, generator=gen) * lam.sqrt() * ((nu - 2.0) / chi).sqrt()
        Ch = Zs.T @ Zs / n
        lh, Vh = torch.linalg.eigh(Ch)
        Rh = core(Vh[:, d - k:], lh[d - k:], 1.0 / lh[:d - k].mean())
        gaps.append((Rh.diagonal() * lam).sum().item() - d)
    gaps = torch.tensor(gaps)
    ratio = gaps.mean().item() / pred
    print(f"       multivariate-t rows, ν = 5: mean gap / (5) = {ratio:.2f} ± {se(gaps) / pred:.2f} (Gaussian rows give 1; (ν-2)/(ν-4) = 3)")
    check("multivariate-t rows: the Gaussian formula (5) underestimates the gap (4 s.e. above 1.5x; 1.5 - ratio + 4 s.e.)", 1.5 - ratio + 4 * se(gaps) / pred, 0.0)

    # dependence within a block: each independent row repeated c times (c effective-row deficit); the general form of
    # (5) in the block-level variances v_ij of C - C0 then predicts c times the independent-row value
    c_rep, n, trials = 4, 4000, 1500
    v_emp = torch.zeros(d, d)
    gaps = []
    for _ in range(trials):
        Zs = (torch.randn(n // c_rep, d, generator=gen) * lam.sqrt()).repeat_interleave(c_rep, 0)
        Ch = Zs.T @ Zs / n
        v_emp += (Ch - torch.diag(lam)).square() / trials
        lh, Vh = torch.linalg.eigh(Ch)
        Rh = core(Vh[:, d - k:], lh[d - k:], 1.0 / lh[:d - k].mean())
        gaps.append((Rh.diagonal() * lam).sum().item() - d)
    gaps = torch.tensor(gaps)
    ti, tb = lam[d - k:], lam[:d - k].mean()
    vr = v_emp[d - k:, d - k:]
    gen_pred = ((vr.diagonal() / ti.square()).sum() + ((vr / (ti[:, None] * ti[None, :])).sum() - (vr.diagonal() / ti.square()).sum())
                + (2.0 * v_emp[d - k:, :d - k] * ((ti - tb) / (ti * tb))[:, None] / (ti[:, None] - lam[None, :d - k])).sum()
                + c_rep * 2.0 / n).item()
    print(f"       rows repeated {c_rep} times: mean gap {gaps.mean().item():.4f} ± {se(gaps):.4f}; (5) from measured v_ij {gen_pred:.4f}; independent-row value {pred:.4f}")
    check("dependent rows: |mean gap - (5) with measured block-level variances| <= 4 s.e. + 8%", abs(gaps.mean().item() - gen_pred) - 4 * se(gaps) - 0.08 * gen_pred, 0.0)
    check("dependent rows: the independent-row value is rejected (4 s.e. / |difference|)", 4 * se(gaps) / abs(gaps.mean().item() - pred), 1.0)

    # running-average weights over t blocks of r rows: n = r (1 + β)(1 - β^t) / ((1 - β)(1 + β^t))
    beta_e, t_e, r_e, trials = 0.9, 40, 100, 1500
    wts = (1.0 - beta_e) * beta_e ** torch.arange(t_e - 1, -1, -1.0)
    wts = wts / wts.sum()
    n_eff = r_e * (1 + beta_e) * (1 - beta_e ** t_e) / ((1 - beta_e) * (1 + beta_e ** t_e))
    check("effective count formula equals r / Σ w_s² for normalized weights", abs(n_eff - r_e / wts.square().sum().item()) / n_eff, 1e-12)
    pred_e = 2.0 / n_eff * (k + k * (k - 1) / 2 + 1 + k * (d - k))
    gaps = []
    for _ in range(trials):
        Zs = torch.randn(t_e, r_e, d, generator=gen) * lam.sqrt()
        Ch = torch.einsum("s,sri,srj->ij", wts / r_e, Zs, Zs)
        lh, Vh = torch.linalg.eigh(Ch)
        Rh = core(Vh[:, d - k:], lh[d - k:], 1.0 / lh[:d - k].mean())
        gaps.append((Rh.diagonal() * lam).sum().item() - d)
    gaps = torch.tensor(gaps)
    print(f"       running-average weights (β = {beta_e}, {t_e} blocks of {r_e} rows, n = {n_eff:.0f}): mean gap {gaps.mean().item():.4f} ± {se(gaps):.4f}; (5g) {pred_e:.4f}; with n = t r {2.0 / (t_e * r_e) * (k + k * (k - 1) / 2 + 1 + k * (d - k)):.4f}")
    check("running-average weights: |mean gap - (5g) at the effective count| <= 3 s.e. + 10% (n is small here)", abs(gaps.mean().item() - pred_e) - 3 * se(gaps) - 0.10 * pred_e, 0.0)
    check("running-average weights: the count t r is rejected (4 s.e. / |difference|)", 4 * se(gaps) / abs(gaps.mean().item() - 2.0 / (t_e * r_e) * (k + k * (k - 1) / 2 + 1 + k * (d - k))), 1.0)

    print("[6] equivariance: the hypothesis and a witness of its failure when D is estimated")
    lam = spectra(d, k, gen)["generic"]
    V = orth(d, d, gen)
    C = (V * lam) @ V.T
    S = torch.diag(torch.sign(torch.randn(d, generator=gen)))
    Q = V @ S @ V.T
    check("Q = V S Vᵀ (S a sign matrix) fixes C", (Q @ C @ Q.T - C).abs().max().item(), 1e-10)
    Pi = (lambda U: U @ U.T)(orth(d, k, gen))                 # a projector that is not spanned by eigenvectors
    check("a projector not spanned by eigenvectors is moved by such a Q by more than 0.05 (0.05 - moved)", 0.05 - (Q @ Pi @ Q.T - Pi).abs().max().item(), 0.0)
    Pe = V[:, :k] @ V[:, :k].T
    check("a projector spanned by eigenvectors is fixed by it", (Q @ Pe @ Q.T - Pe).abs().max().item(), 1e-10)

    def span_est(Mx):
        g = Mx.diagonal().rsqrt()
        Uw = torch.linalg.eigh(Mx * g[:, None] * g[None, :])[1][:, d - k:]
        Uraw = torch.linalg.qr(Uw / g[:, None]).Q              # span of D^1/2 U in raw coordinates
        return Uraw @ Uraw.T

    Qr = orth(d, d, gen)
    viol = (span_est(Qr @ M @ Qr.T) - Qr @ span_est(M) @ Qr.T).abs().max().item()
    check("with D = diag M the retained span is NOT rotation-equivariant in raw coordinates (0.05 - violation)", 0.05 - viol, 0.0)

    print("[7] the online rule: identities and the fixed points of its mean map")
    beta = 0.9
    rho = 1.0 - beta
    U, K, ell = orth(d, k, gen), 0.5 + 3.0 * torch.rand(k, generator=gen), 0.8
    Zt = torch.randn(5, d, generator=gen)
    N = ell * I + (U * (K - ell)) @ U.T
    Cs = beta * N + rho * Zt.T @ Zt
    Vb = Zt @ U
    check("Ĉ_s U / β = U K + (ρ/β) Z̃ᵀ Z̃ U", (Cs @ U / beta - (U * K + (rho / beta) * Zt.T @ Vb)).abs().max().item(), 1e-12)
    Kn = beta * K + rho * Vb.square().sum(0)
    ln = beta * ell + rho * (Zt.square().sum() - Vb.square().sum()) / (d - k)
    check("K ← βK + ρ‖Z̃u_i‖² is the Rayleigh quotient of Ĉ_s at u_i", (Kn - ((Cs @ U) * U).sum(0)).abs().max().item(), 1e-12)
    check("ℓ ← βℓ + ρ(‖Z̃‖² - ‖Z̃U‖²)/(d-k) = tr(PĈ_s)/(d-k) = [tr Ĉ_s - Σ K_i^new]/(d-k)", max(abs(ln - (Cs.diagonal().sum() - ((Cs @ U) * U).sum()) / (d - k)).item(), abs(ln - (Cs.diagonal().sum() - Kn.sum()) / (d - k)).item()), 1e-12)

    def mean_step(U, K, ell, C0):
        Vc = C0 @ U
        Kn = beta * K + rho * (Vc * U).sum(0)
        ln = beta * ell + rho * (C0.diagonal().sum() - (Vc * U).sum()) / (d - k)
        Qn, Rn = torch.linalg.qr(U * K + (rho / beta) * Vc)
        return Qn * torch.sign(Rn.diagonal()), Kn, ln

    lam = torch.cat([torch.linspace(0.3, 1.7, d - k), torch.tensor([3.0, 4.0, 5.0, 7.0, 9.0, 12.0])])
    V = orth(d, d, gen)
    C0 = (V * lam) @ V.T
    for tag, ret in (("top-k", list(range(d - k, d))), ("a subset that misses the largest eigenvalue", [0] + list(range(d - k, d - 1)))):
        comp = [i for i in range(d) if i not in ret]
        U, K, ell = V[:, ret].clone(), lam[ret].clone(), lam[comp].mean()
        Un, Kn_, ln_ = mean_step(U, K, ell, C0)
        check(f"{tag}: every eigenvector subset with its Theorem 2 scalars is a fixed point", max((Un - U).abs().max().item(), (Kn_ - K).abs().max().item(), abs(ln_ - ell).item()), 1e-12)
        Up = torch.linalg.qr(U + 1e-6 * torch.randn(d, k, generator=gen)).Q
        d0 = (Up @ Up.T - U @ U.T).norm().item()
        Kp, lp = K.clone(), ell
        for _ in range(400):
            Up, Kp, lp = mean_step(Up, Kp, lp, C0)
        d1 = (Up @ Up.T - U @ U.T).norm().item()
        print(f"       {tag}: span distance after a 1e-6 perturbation and 400 mean steps: {d0:.1e} -> {d1:.1e}")
        if tag == "top-k":
            check("top-k is stable (distance shrinks)", d1 / d0, 1.0)
        else:
            check("the other subset is unstable (1 / growth)", d0 / d1, 1e-2)
    ret = list(range(d - k, d))
    U, K, ell = V[:, ret].clone(), lam[ret].clone(), lam[:d - k].mean()
    eps_, i_, j_ = 1e-6, 2, 5
    Up = U.clone()
    Up[:, i_] = Up[:, i_] + eps_ * V[:, j_]
    Un, _, _ = mean_step(Up, K, ell, C0)
    rate = (V[:, j_] @ Un[:, i_]).abs().item() / eps_
    check("(iv): a perturbation of column i toward complement eigenvector j is multiplied by β + ρ τ_j / τ_i", abs(rate - (beta + rho * lam[j_] / lam[ret[i_]]).item()), 1e-5)
    check("... which differs from β alone (the forgetting rate of the weights)", 1e-3 - abs(rate - beta), 0.0)
    U, K, ell = orth(d, k, gen), torch.ones(k), 1.0
    for _ in range(6000):
        U, K, ell = mean_step(U, K, ell, C0)
    check("mean map from a random basis: span -> top-k eigenvectors", (U @ U.T - V[:, d - k:] @ V[:, d - k:].T).norm().item(), 1e-6)
    check("... weights -> their eigenvalues (as a set)", (torch.sort(K).values - lam[d - k:]).abs().max().item(), 1e-6)
    check("... level -> mean of the other eigenvalues", abs(ell - lam[:d - k].mean()).item(), 1e-6)
    # weights carried to the moved basis differ from its Rayleigh quotients by the product of displacement and residual
    U, K, ell = orth(d, k, gen), 0.5 + 3.0 * torch.rand(k, generator=gen), 0.8
    errs = []
    for rho_ in (0.02, 0.01):
        b_ = 1.0 - rho_
        Cs = b_ * (ell * I + (U * (K - ell)) @ U.T) + rho_ * Zt.T @ Zt
        Kn = b_ * K + rho_ * (Zt @ U).square().sum(0)
        Qn, Rn = torch.linalg.qr(U * K + (rho_ / b_) * Zt.T @ (Zt @ U))
        Un = Qn * torch.sign(Rn.diagonal())
        errs.append((((Cs @ Un) * Un).sum(0) - Kn).abs().max().item())
    check("carried weights vs Rayleigh quotients at the moved basis: error ratio at ρ = .02 / .01 is 4 (second order)", abs(errs[0] / errs[1] - 4.0), 0.5)

    print("[8] the quadratic objective L = ‖I - C^1/2 R C^1/2‖² at a fixed level: same directions, other selection and weights")
    gen3 = torch.Generator().manual_seed(3)
    dd, kk = 10, 3

    def quad(U, y, w, C):
        RC = (w * torch.eye(C.shape[0]) + (U * (y - w)) @ U.T) @ C
        return C.shape[0] - 2.0 * RC.diagonal().sum() + (RC * RC.T).sum()

    worst, sel_diff = math.inf, 0
    for trial in range(6):
        lam = torch.sort(torch.exp(1.2 * torch.randn(dd, generator=gen3))).values
        V = orth(dd, dd, gen3)
        C = (V * lam) @ V.T
        w = (0.4, 1.0, 2.5)[trial % 3] / lam.mean().item()
        idx = torch.argsort((1.0 - w * lam).abs(), descending=True)[:kk]
        pred = quad(V[:, idx], 1.0 / lam[idx], w, C).item()
        comp = [i for i in range(dd) if i not in idx.tolist()]
        check(f"trial {trial}: L at the k largest |1 - wλ| with K = λ equals Σ over the rest of (1 - wλ)²", abs(pred - (1.0 - w * lam[comp]).square().sum().item()), 1e-9)
        sel_diff += set(idx.tolist()) != set(torch.argsort(f(w * lam), descending=True)[:kk].tolist())
        for _ in range(8):
            X = torch.randn(dd, kk, generator=gen3).requires_grad_(True)
            ly = torch.zeros(kk, requires_grad=True)
            opt = torch.optim.LBFGS([X, ly], lr=0.5, max_iter=400, tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                v = quad(torch.linalg.qr(X).Q, ly.exp(), w, C)
                v.backward()
                return v

            opt.step(closure)
            worst = min(worst, quad(torch.linalg.qr(X.detach()).Q, ly.detach().exp(), w, C).item() - pred)
    check("no L-BFGS run over (U, K) goes below that value", -worst, 1e-7)
    print(f"       selections of the two criteria at the same level differ in {sel_diff} of 6 spectra")
    U, w = orth(d, k, gen), 0.9
    lam = spectra(d, k, gen)["generic"]
    V = orth(d, d, gen)
    C = (V * lam) @ V.T
    G = U.T @ C @ U
    a, a2 = G.diagonal(), ((C @ U) * (C @ U)).sum(0)
    W = torch.linalg.solve(G.square(), a - w * a2)
    y = (w + W).clone().requires_grad_(True)
    gy, = torch.autograd.grad(quad(U, y, w, C), [y])
    check("arbitrary basis: weights solve Σ_m (u_iᵀCu_m)² (1/K_m - w) = a_i - w a2_i", gy.abs().max().item(), 1e-9)
    y1 = (w + (a - w * a2) / a.square()).clone().requires_grad_(True)
    gy1, = torch.autograd.grad(quad(U, y1, w, C), [y1])
    check("... and the one-direction formula w + (a - w a2)/a² does NOT (1e-3 - |gradient|)", 1e-3 - gy1.abs().max().item(), 0.0)
    comp_l = lam[:d - k]
    wq = torch.tensor((comp_l.sum() / comp_l.square().sum()).item(), requires_grad=True)
    gw, = torch.autograd.grad(quad(V[:, d - k:], 1.0 / lam[d - k:], wq, C), [wq])
    check("L: at an eigenbasis the level Σλ²/Σλ of the complement zeroes dL/dw", abs(gw.item()), 1e-8)
    wm = torch.tensor(1.0 / comp_l.mean().item(), requires_grad=True)
    gwm, = torch.autograd.grad(quad(V[:, d - k:], 1.0 / lam[d - k:], wm, C), [wm])
    check("L: ... and the mean of the complement (the level of Φ) does not (1e-3 - |dL/dw|)", 1e-3 - abs(gwm.item()), 0.0)
    Mq = C
    thq = (0.3 * torch.randn(d, generator=gen)).requires_grad_(True)
    Uq, Kq = orth(d, k, gen), 0.5 + 3.0 * torch.rand(k, generator=gen)

    def member_q(th):
        gq = (-0.5 * th).exp()
        return gq[:, None] * core(Uq, Kq, w) * gq[None, :]

    Lq = lambda Yq: d - 2.0 * (Yq * Mq).sum() + ((Yq @ Mq) * (Yq @ Mq).T).sum()
    gq_, = torch.autograd.grad(Lq(member_q(thq)), [thq])
    Yq = member_q(thq.detach())
    YM = Yq @ Mq
    check("L: dL/dlog D_j = 2 (YM)_jj - 2 (YMYM)_jj", (gq_ - 2.0 * (YM.diagonal() - (YM @ YM).diagonal())).abs().max().item(), 1e-9)
    Psi = lambda Yq: ((Yq @ Mq) * Yq).sum() - 2.0 * Yq.diagonal().sum()
    gp_, = torch.autograd.grad(Psi(member_q(thq)), [thq])
    check("Ψ = tr(YMY) - 2 tr Y: dΨ/dlog D_j = 2 Y_jj - (YMY)_jj - (Y²M)_jj", (gp_ - (2.0 * Yq.diagonal() - (Yq @ Mq @ Yq).diagonal() - (Yq @ Yq @ Mq).diagonal())).abs().max().item(), 1e-9)
    # Ψ at D = I: same weights and level as Theorem 2(a) at any basis; selection by (wλ - 1)² / λ
    cq = ((C @ Uq) * Uq).sum(0)
    eta = (1.0 / cq).clone().requires_grad_(True)
    wp = torch.tensor(((d - k) / (C.diagonal().sum() - cq.sum())).item(), requires_grad=True)
    ge, gwp = torch.autograd.grad(Psi(wp * torch.eye(d) + (Uq * (eta - wp)) @ Uq.T), [eta, wp])
    check("Ψ at D = I: K_i = u_iᵀCu_i and 1/w = tr(PC)/(d-k) zero its gradient at an arbitrary basis", max(ge.abs().max().item(), abs(gwp.item())), 1e-9)
    dd, kk, worst_p, n_diff = 8, 3, 0.0, 0
    for trial in range(20):
        lam8 = torch.sort(torch.exp(1.5 * torch.randn(dd, generator=gen3))).values
        w8 = 1.0 / lam8.mean().item()
        val = lambda r_: (-(1.0 / lam8[list(r_)]).sum() + sum(w8 * w8 * lam8[i] - 2.0 * w8 for i in range(dd) if i not in r_)).item()
        bf = min(itertools.combinations(range(dd), kk), key=val)
        pick = torch.argsort((w8 * lam8 - 1.0).square() / lam8, descending=True)[:kk]
        worst_p = max(worst_p, abs(val(bf) - val(tuple(pick.tolist()))))
        n_diff += set(pick.tolist()) != set(torch.argsort(f(w8 * lam8), descending=True)[:kk].tolist())
    check("Ψ at D = I and fixed w: enumeration over subsets = the k largest (wλ - 1)²/λ", worst_p, 1e-10)
    print(f"       the selections of Ψ and Φ at the same level differ in {n_diff} of 20 spectra")
    # invariance: Φ(BᵀYB; B^-1 A B^-T) - Φ(Y; A) does not depend on Y; the same difference for Ψ and L does
    Bm = torch.randn(d, d, generator=gen) / math.sqrt(d) + torch.eye(d)
    Bi = torch.linalg.inv(Bm)
    Ab = Bi @ Mq @ Bi.T
    PhiF = lambda Yq, A: (Yq * A).sum() - torch.linalg.slogdet(Yq)[1]
    LF = lambda Yq, A: d - 2.0 * (Yq * A).sum() + ((Yq @ A) * (Yq @ A).T).sum()
    PsiF = lambda Yq, A: ((Yq @ A) * Yq).sum() - 2.0 * Yq.diagonal().sum()
    Y1, Y2 = member_q(thq.detach()), member_q(thq.detach() + 0.3 * torch.randn(d, generator=gen))
    dif = lambda F: ((F(Bm.T @ Y1 @ Bm, Ab) - F(Y1, Mq)) - (F(Bm.T @ Y2 @ Bm, Ab) - F(Y2, Mq))).abs().item()
    check("Φ(BᵀYB; B^-1 A B^-T) - Φ(Y; A) is the same for two members Y", dif(PhiF), 1e-9)
    check("L is invariant too (its value depends on the spectrum of YA only)", dif(LF), 1e-8)
    check("Ψ is not (1e-3 - difference)", 1e-3 - dif(PsiF), 0.0)

    print("[9] selection: unit level against the fitted level, and the constraint K_i >= ℓ (Gaussian rows, D = diag M)")

    def pop_excess(V, ret, Kr, ell, C0w):
        Rr = core(V[:, ret], Kr, 1.0 / ell)
        return ((Rr * C0w).sum() - torch.linalg.slogdet(Rr)[1] - C0w.shape[0] - torch.linalg.slogdet(C0w)[1]).item()

    gen4 = torch.Generator().manual_seed(4)
    for name, tau, n in (("flat complement, six large eigenvalues", torch.cat([torch.ones(d - k), torch.tensor([3.0, 4.0, 5.0, 7.0, 9.0, 12.0])]), 1000),
                         ("identity covariance", torch.ones(d), 125)):
        trials, b_unit, b_scan, e_unit, e_scan, e_top = 200, 0, 0, 0.0, 0.0, 0.0
        for _ in range(trials):
            Qr = orth(d, d, gen4)
            C0 = (Qr * tau) @ Qr.T
            Zs = torch.randn(n, d, generator=gen4) @ torch.linalg.cholesky(C0).T
            Ms = Zs.T @ Zs / n
            g = Ms.diagonal().rsqrt()
            lam, V = torch.linalg.eigh(Ms * g[:, None] * g[None, :])
            C0w = C0 * g[:, None] * g[None, :]
            idx = torch.argsort(f(lam), descending=True)[:k]
            b_unit += bool((idx < d - k).any() and (lam[idx] < 1.0).any())
            e_unit += pop_excess(V, idx, lam[idx], 1.0, C0w)
            j, _ = scan(lam, k)
            b_scan += j > 0
            ret = list(range(j)) + list(range(j + d - k, d))
            e_scan += pop_excess(V, ret, lam[ret], lam[j:j + d - k].mean(), C0w)
            top = list(range(d - k, d))
            e_top += pop_excess(V, top, lam[top], lam[:d - k].mean(), C0w)
        print(f"       {name}, n = {n}: bottom eigenvalues retained at unit level in {b_unit}/{trials}, by the scan in {b_scan}/{trials};"
              f" population Φ above its minimum: unit level {e_unit / trials:.2f}, scan {e_scan / trials:.2f}, top-k at the fitted level {e_top / trials:.2f}")
        check(f"{name}: the unit-level minimizer retains eigenvalues below 1 (1 - fraction of trials)", 1.0 - b_unit / trials, 0.05)
        if name.startswith("flat"):
            check("flat complement: the scan at the fitted level returns the k largest (fraction of trials with bottom retained)", b_scan / trials, 0.05)
            check("flat complement: unit level is worse than top-k at the fitted level on the population criterion", (e_top - e_unit) / trials, 0.0)
        else:
            check("identity covariance: the unconstrained scan retains bottom eigenvalues (1 - fraction)", 1.0 - b_scan / trials, 0.05)
            check("identity covariance: top-k at the fitted level beats the unconstrained scan on the population criterion", (e_top - e_scan) / trials, 0.0)
    dd, kk, worst_c, n_feas = 10, 3, math.inf, 0
    for trial in range(40):
        lam = torch.sort(torch.exp(1.5 * torch.randn(dd, generator=gen4))).values
        V = orth(dd, dd, gen4)
        C = (V * lam) @ V.T
        top = list(range(dd - kk, dd))
        v_top = phi(torch.ones(dd), V[:, top], lam[top], 1.0 / lam[:dd - kk].mean().item(), C).item()
        for _ in range(200):                                       # random feasible members: K_i >= ℓ
            ell = math.exp(torch.randn(1, generator=gen4).item())
            Kc = ell * (1.0 + torch.exp(torch.randn(kk, generator=gen4)))
            worst_c = min(worst_c, phi(torch.ones(dd), orth(dd, kk, gen4), Kc, 1.0 / ell, C).item() - v_top)
        for r_ in itertools.combinations(range(dd), kk):           # eigenvector subsets feasible at their own scalars
            comp = [i for i in range(dd) if i not in r_]
            if (lam[list(r_)] >= lam[comp].mean()).all():
                n_feas += 1
                worst_c = min(worst_c, phi(torch.ones(dd), V[:, list(r_)], lam[list(r_)], 1.0 / lam[comp].mean().item(), C).item() - v_top)
    check(f"with K_i >= ℓ, top-k with the Theorem 2(a) scalars is not beaten by 8000 random feasible members or {n_feas} feasible subsets", -worst_c, 1e-10)

    print("DSIDE_COHERENT_OK" if OK else "DSIDE_COHERENT_FAILED", flush=True)
    return OK


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
