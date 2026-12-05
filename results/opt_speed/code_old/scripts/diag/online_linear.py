"""The criterion LINEAR in the second moment for the diagonal + rank-k d-side family, and the online rule it gives.

Family (results/online_linear/derivation.md): X = D^-1/2 Y D^-1/2, Y = w P + U M^-1 Uᵀ, P = I - U Uᵀ, U (d x k)
orthonormal, M (k x k) positive definite (the covariance-side core; diagonal M = K is the note's weights), level
ℓ = 1 / w. Criterion K(X) = tr(X T) - log det X = 2 KL(N(0, T) || N(0, X^-1)) + const, minimizer T^-1.

Online rule ("adf"): with the model covariance Σ_model = D^1/2 (ℓ P + U M Uᵀ) D^1/2 = X^-1 and one row block Z_s,
the one-step target is Σ_s = β Σ_model + (1 - β) Z_sᵀ Z_s (β the running average's own decay); every block of
parameters takes its exact minimizer of K(.; Σ_s) with the others fixed, or one majorize-minimize step of it, all
statistics of block s evaluated at the parameters fixed BEFORE block s ("jacobi"):
    M  <- β M + ρ VᵀV                        V = Z̃ U, Z̃ = Z D^-1/2, ρ = 1 - β          (exact, fixed U and D)
    ℓ  <- β ℓ + ρ (‖Z̃‖² - ‖V‖²) / (d - k)                                                (exact, fixed U and D)
    D_j <- D_j (β + ρ â_j)                   â_j = (Y Z̃ᵀ Z̃)_jj                           (fixed point of (Y C)_jj = 1)
    U  <- orth(U + (ρ / β) P Z̃ᵀ V M^-1)     the generalized power step of tr(Y Σ_s) over U  (MM step where M > ℓ)
"gs" evaluates the block's core at the NEW basis (the self term); "newton" scales the U step by (M - ℓ)^-1 (the
first-order exact minimizer over U). No rate other than β appears.

Replay (conventions of dmm_dirs.py: polon's sketch and all fits on streams 0-2, J× on streams 4, 5, target
T / τ + 1e-8 I, polon's diagonal D0 = pooled raw diagonal / τ + 1e-8): the rule starts from polon's state at --start
and updates at every fit-stream update. Scored at --steps: J×, and the held-out value of the criterion at the member's
best scale per coordinate, Kt = log(tr(X T̄) / d) + 1 - log det(X) / d - mean log D0 (T̄ the mean of the two held-out
running averages; differences of Kt between members are differences of K / d at each member's best scale).
Members: polon; polon with the criterion's level; the rule's variants; the batch optimum of the criterion in the
family from the dense running average of streams 0-2 (selection by the exact scan = KL mass at the optimal level, or
the k largest; at polon's diagonal and after --batch_it fixed-point steps of the diagonal); F1 / F0 of family_floor.

    python scripts/diag/online_linear.py --selftest
    python scripts/diag/online_linear.py --side 3.q_proj.B --out results/online_linear/3.q_proj.B.json
"""
import argparse
import itertools
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers

SAVE = "/mnt/ceph/users/nghosh/dside_kl_fit/family_floor"
VARIANTS = {  # name: (blocks, order, U step)
    "adf": ("UKlD", "jacobi", "pow"),
    "adf_newton": ("UKlD", "jacobi", "newton"),
    "adf_noD": ("UKl", "jacobi", "pow"),
    "adf_noU": ("KlD", "jacobi", "pow"),
    "adf_Kl": ("Kl", "jacobi", "pow"),
    "adf_gs": ("UKlD", "gs", "pow"),
    "adf_fD": ("UKlDF", "jacobi", "pow"),
    # diagonal weights K (k numbers) in place of the k x k core; U by one orthogonal-iteration step on Σ_s
    "adfd": ("UKlDd", "jacobi", "orth"),
    "adfd_noD": ("UKld", "jacobi", "orth"),
    "adfd_noU": ("KlDd", "jacobi", "orth"),
    "adfd_Kl": ("Kld", "jacobi", "orth"),
    "adfd_gs": ("UKlDd", "gs", "orth"),
}


def sym(A):
    return 0.5 * (A + A.T)


def adf_step(st, Z, beta, blocks="UKlD", order="jacobi", ustep="pow"):
    """One update of the rule from one row block Z (r x d, raw units). st: D (d), U (d x k), M (k x k, fp64), ell."""
    D, U, M, ell = st["D"], st["U"], st["M"], st["ell"]
    d, k = U.shape
    rho = 1.0 - beta
    Zt = Z * D.rsqrt()
    V = Zt @ U
    w = 1.0 / ell
    eye = torch.eye(k, dtype=M.dtype, device=M.device)
    Minv = torch.linalg.inv(M)
    z2 = Zt.double().square().sum().item()
    VtV = (V.T @ V).double()
    if "D" in blocks:
        YZ = w * Zt + (V @ (Minv - w * eye).to(V.dtype)) @ U.T
        a = (YZ * Zt).sum(0)
    else:
        a = Zt.square().sum(0)                  # the k = 0 form of the same rule: the raw-diagonal running average
    tr_model = (d - k) * ell + M.diagonal().sum().item()
    if "U" in blocks and ustep == "orth":
        # (β Σ_model + ρ S) U / β = U K + (ρ / β) Z̃ᵀ V for diagonal K; QR keeps the column order
        Q, Rq = torch.linalg.qr(U * M.diagonal().to(U.dtype) + (rho / beta) * (Zt.T @ V))
        Un = Q * torch.sign(Rq.diagonal()).unsqueeze(0)
        st["step_sq"] += 1.0 - ((U * Un).sum(0).square()).mean().item()
        if order == "gs":
            Vn = Zt @ Un
            VtV = (Vn.T @ Vn).double()
        Mn = beta * M + rho * VtV
        st["U"] = Un
    elif "U" in blocks:
        R = Zt.T @ V - U @ VtV.to(U.dtype)
        A = Minv if ustep == "pow" else torch.linalg.inv(M - ell * eye)
        Dl = (rho / beta) * (R @ A.to(R.dtype))
        DtD = (Dl.T @ Dl).double()
        L = torch.linalg.cholesky(eye + DtD)
        Un = torch.linalg.solve_triangular(L.to(U.dtype), (U + Dl).T, upper=False).T
        if order == "gs":
            Vn = V + Zt @ Dl
            VtV = (Vn.T @ Vn).double()
        Mn = beta * (M + ell * DtD) + rho * VtV
        Mn = torch.linalg.solve_triangular(L, torch.linalg.solve_triangular(L, Mn, upper=False).T, upper=False)
        st["U"] = Un
        st["step_sq"] += DtD.diagonal().sum().item() / k
    else:
        Mn = beta * M + rho * VtV
    if "d" in blocks:
        Mn = torch.diag(Mn.diagonal())
    st["M"] = sym(Mn)
    st["ell"] = (beta * tr_model + rho * z2 - Mn.diagonal().sum().item()) / (d - k)
    if "F" in blocks:       # the D step divided by the diagonal of the model's Fisher information in log D
        lj = U.square().sum(1)
        H = 0.5 * (1.0 + (w * (1.0 - lj) + ((U @ Minv.to(U.dtype)) * U).sum(1)) * (ell * (1.0 - lj) + ((U @ M.to(U.dtype)) * U).sum(1)))
        Dn = D * torch.exp(rho * (a - 1.0) / H)
    else:
        Dn = D * (beta + rho * a)
    st["D"] = Dn.clamp_min(1e-8 * Dn.max())
    st["n"] += 1


def member(st):
    """(D, w, U, W) of a rule state: X = D^-1/2 (w I + U W Uᵀ) D^-1/2."""
    w = 1.0 / st["ell"]
    k = st["U"].shape[1]
    return st["D"], w, st["U"], torch.linalg.inv(st["M"]) - w * torch.eye(k, dtype=st["M"].dtype, device=st["M"].device)


def score(T4, T5, D, w, U, W, off):
    """J×, Kt and the scale c = tr(X T̄) / d of X = D^-1/2 (w I + U W Uᵀ) D^-1/2 against the held-out pair (fp64).
    U need not be orthonormal. off = mean log D0 (a constant of the step)."""
    d = T4.shape[0]
    g = D.double().rsqrt()
    Ud, Wd = U.double(), W.double()

    def y(T):
        Ch = T * g.unsqueeze(1) * g.unsqueeze(0)
        return w * Ch + (Ch @ Ud) @ (Wd @ Ud.T)

    Y4 = y(T4)
    N = 0.5 * Y4.diagonal().sum()
    Y5 = y(T5)
    N = N + 0.5 * Y5.diagonal().sum()
    Q = (Y4 * Y5.T).sum()
    del Y4, Y5
    k = U.shape[1]
    ld = 2.0 * g.log().sum() + d * math.log(w) + torch.linalg.slogdet(torch.eye(k, dtype=torch.float64, device=U.device) + Wd @ (Ud.T @ Ud) / w)[1]
    return dict(J=(1.0 - N / (d * Q).sqrt()).item(), Kt=(torch.log(N / d) + 1.0 - ld / d - off).item(), c=(N / d).item())


def batch_k1(T, D0, k, select, n_it, edt):
    """Batch optimum of K in the family against the dense matrix T (floor included): at a diagonal D the optimum of
    (U, K, ℓ) is closed form (eigenvectors of C = D^-1/2 T D^-1/2, K = their eigenvalues, ℓ = the mean of the
    complement's eigenvalues, retained set = the exact scan over contiguous complements, or the k largest); the
    diagonal follows the fixed point D <- D diag(Y C). Returns the members at iteration 0 and n_it and the trace of
    the in-sample K / d."""
    d = T.shape[0]
    D = D0.clone()
    out, trace = {}, []
    for it in range(n_it + 1):
        s = D.rsqrt()
        lam, V = torch.linalg.eigh(sym(T * s.unsqueeze(1) * s.unsqueeze(0)).to(edt))
        lam = lam.clamp_min(1e-12)
        j = 0
        if select == "kl":                          # retain the j smallest and the k - j largest
            c1 = torch.cat([lam.new_zeros(1), lam.double().cumsum(0)])
            c2 = torch.cat([lam.new_zeros(1).double(), lam.double().log().cumsum(0)])
            js = torch.arange(k + 1, device=lam.device)
            val = (d - k) * ((c1[js + d - k] - c1[js]) / (d - k)).log() - (c2[js + d - k] - c2[js])
            j = int(val.argmin())
        idx = torch.cat([torch.arange(j, device=lam.device), torch.arange(j + d - k, d, device=lam.device)])
        comp = lam[j:j + d - k].double()
        ell = comp.mean().item()
        U, K = V[:, idx].to(T.dtype).contiguous(), lam[idx].double()
        trace.append(dict(it=it, K_per_d=((D.double().log().sum() + (d - k) * math.log(ell) + K.log().sum()) / d + 1.0).item(),
                          ell=ell, n_bottom=j, K_min=K.min().item(), K_max=K.max().item(), excess_per_d=((d - k) * math.log(ell) - comp.log().sum().item()) / d))
        if it in (0, n_it):
            out[it] = (D.clone(), 1.0 / ell, U, torch.diag(1.0 / K - 1.0 / ell))
        if it < n_it:
            a = (T.diagonal() * s * s).double() / ell + (U.double().square() * (1.0 - K / ell)).sum(1)
            D = (D.double() * a).to(D.dtype)
            D = D.clamp_min(1e-12 * D.max())
        del lam, V
    return out, trace


# ------------------------------------------------------------------------------------------------------------------
def selftest():
    torch.manual_seed(0)
    dt = torch.float64
    d, k, r, n = 40, 6, 5, 9
    col = torch.linspace(0.3, 2.0, d, dtype=dt)
    Z = torch.randn(n, r, d, dtype=dt) * col
    rel = lambda x, y: ((x - y).norm() / y.norm().clamp_min(1e-300)).item()
    tang = lambda U, G: G - U @ sym(U.T @ G)
    ok = True

    def check(name, val, tol):
        nonlocal ok
        good = val < tol
        ok = ok and good
        print(f"  {'ok ' if good else 'FAIL'} {name}: {val:.2e} (< {tol:g})")

    # (1) per-block gradients against autograd of the true criterion tr(X S) - log det X
    U0 = torch.linalg.qr(torch.randn(d, k, dtype=dt)).Q
    eta0, w0, th0 = 0.2 + torch.rand(k, dtype=dt), 0.7, 0.3 * torch.randn(d, dtype=dt)

    def crit(th, U, eta, w, S):
        g = (-0.5 * th).exp()
        Y = w * torch.eye(d, dtype=dt) + (U * (eta - w)) @ U.T
        return ((Y * (S * g.unsqueeze(1) * g.unsqueeze(0))).sum() - torch.linalg.slogdet(Y)[1] + th.sum())

    def formulas(th, U, eta, w, Zs):
        Zt = Zs * (-0.5 * th).exp()
        V = Zt @ U
        s = V.square().sum(0)
        a = Zt.square().sum() - s.sum()
        aj = ((w * Zt + (V * (eta - w)) @ U.T) * Zt).sum(0)
        return 1.0 - aj, 2.0 * (Zt.T @ V) * (eta - w), s - 1.0 / eta, a - (d - k) / w

    acc = None
    for i in range(n):
        th, U, eta = th0.clone().requires_grad_(True), U0.clone().requires_grad_(True), eta0.clone().requires_grad_(True)
        w = torch.tensor(w0, dtype=dt, requires_grad=True)
        g_ = torch.autograd.grad(crit(th, U, eta, w, Z[i].T @ Z[i]), [th, U, eta, w])
        f_ = formulas(th0, U0, eta0, w0, Z[i])
        if i == 0:
            check("d K^/d log D  = 1 - a_j", rel(f_[0], g_[0]), 1e-10)
            check("d K^/d U (tangent) = 2 Z̃ᵀV (η - w)", rel(tang(U0, f_[1]), tang(U0, g_[1])), 1e-10)
            check("d K^/d η_i = s_i - 1/η_i", rel(f_[2], g_[2]), 1e-10)
            check("d K^/d w = a - (d-k)/w", rel(f_[3], g_[3]), 1e-10)
        acc = list(f_) if acc is None else [x + y for x, y in zip(acc, f_)]
    Cbar = sum(Z[i].T @ Z[i] for i in range(n)) / n
    th, U, eta = th0.clone().requires_grad_(True), U0.clone().requires_grad_(True), eta0.clone().requires_grad_(True)
    w = torch.tensor(w0, dtype=dt, requires_grad=True)
    g_ = torch.autograd.grad(crit(th, U, eta, w, Cbar), [th, U, eta, w])
    for nm, x, y in zip(("log D", "U", "η", "w"), acc, g_):
        x = x / n
        check(f"mean over blocks of the one-block gradient = exact gradient at the mean ({nm})",
              rel(tang(U0, x), tang(U0, y)) if nm == "U" else rel(x, y), 1e-10)

    # (2) closed forms at ANY basis: K_i = u_iᵀ C u_i, ℓ = tr(P C) / (d - k)
    C = Cbar * (-0.5 * th0).exp().unsqueeze(1) * (-0.5 * th0).exp().unsqueeze(0)
    Kc = ((C @ U0) * U0).sum(0)
    ellc = (C.diagonal().sum() - Kc.sum()) / (d - k)
    eta = (1.0 / Kc).requires_grad_(True)
    w = (1.0 / ellc).clone().requires_grad_(True)
    ge, gw = torch.autograd.grad(crit(th0, U0, eta, w, Cbar), [eta, w])
    check("weights K_i = u_iᵀCu_i and level ℓ = tr(PC)/(d-k) zero the η, w gradients at a non-invariant basis",
          max(ge.abs().max().item(), abs(gw.item())), 1e-10)
    # invariant basis: direction gradient vanishes; value identity; level against the quadratic objective's
    lam, Vv = torch.linalg.eigh(C)
    idx = torch.arange(d - k, d)
    Ui = Vv[:, idx].clone().requires_grad_(True)
    eta_i, w_i = 1.0 / lam[idx], 1.0 / lam[:d - k].mean()
    val = crit(th0, Ui, eta_i, w_i, Cbar)
    gU, = torch.autograd.grad(val, [Ui])
    check("invariant basis: tangent gradient for U vanishes", tang(Ui.detach(), gU).norm().item(), 1e-9)
    ld_T = torch.linalg.slogdet(Cbar)[1]
    excess = (d - k) * lam[:d - k].mean().log() - lam[:d - k].log().sum()
    check("K - d - log det T = (d-k) [log AM - mean log] of the complement eigenvalues", abs((val - d - ld_T - excess).item()), 1e-9)
    comp = lam[:d - k]
    print(f"     level: KL 1/w = S1/(d-k) = {comp.mean().item():.4f}; quadratic objective 1/w = S2/S1 = {(comp.square().sum() / comp.sum()).item():.4f} (>= by Cauchy-Schwarz)")
    # in-span rotation condition: (UᵀCU)_ij (η_i - η_j) = 0  <- tangent gradient with U = invariant basis rotated inside its span
    Om = torch.linalg.qr(torch.randn(k, k, dtype=dt)).Q
    Ur = (Vv[:, idx] @ Om).clone().requires_grad_(True)
    gU, = torch.autograd.grad(crit(th0, Ur, eta_i, w_i, Cbar), [Ur])
    Gin = Ur.detach().T @ tang(Ur.detach(), gU)
    Mr = Ur.detach().T @ C @ Ur.detach()
    pred = Mr * (eta_i.unsqueeze(0) - eta_i.unsqueeze(1))
    check("in-span gradient = (UᵀCU)_ij (η_j - η_i) (skew part)", rel(0.5 * (Gin - Gin.T), pred), 1e-9)

    # (3) selection by enumeration (d = 10, k = 3): the optimal retained set
    dd, kk = 10, 3
    n_trial, n_scan, n_klmass, n_polon, n_top, n_ext = 300, 0, 0, 0, 0, 0
    gen = torch.Generator().manual_seed(1)
    for _ in range(n_trial):
        lam = torch.sort(torch.exp(1.5 * torch.randn(dd, generator=gen, dtype=dt))).values
        lam = lam * dd / lam.sum()                      # unit mean (unit diagonal coordinates)
        best = None
        for ret in itertools.combinations(range(dd), kk):
            cmp_ = torch.tensor([i for i in range(dd) if i not in ret])
            v = ((dd - kk) * lam[cmp_].mean().log() - lam[cmp_].log().sum()).item()
            if best is None or v < best[0] - 1e-13:
                best = (v, set(ret), lam[cmp_].mean().item())
        vals = [((dd - kk) * lam[j:j + dd - kk].mean().log() - lam[j:j + dd - kk].log().sum()).item() for j in range(kk + 1)]
        j = min(range(kk + 1), key=lambda i: vals[i])
        scan = set(range(j)) | set(range(j + dd - kk, dd))
        f = lambda x: x - 1 - x.log()
        n_scan += scan == best[1]
        n_ext += best[1] == (set(range(len([i for i in best[1] if i < dd / 2 and i < kk]))) | set(range(dd - (kk - len([i for i in best[1] if i < kk and i < dd / 2])), dd)))
        n_klmass += set(torch.argsort(f(lam / best[2]), descending=True)[:kk].tolist()) == best[1]
        n_polon += set(torch.argsort(f(lam), descending=True)[:kk].tolist()) == best[1]
        n_top += set(range(dd - kk, dd)) == best[1]
    check("selection: brute-force optimum = scan over contiguous complements", 1 - n_scan / n_trial, 1e-12)
    check("selection: optimum = the k largest KL masses f(λ/ℓ*) at its own level ℓ*", 1 - n_klmass / n_trial, 1e-12)
    print(f"     over {n_trial} random spectra (d = {dd}, k = {kk}): optimum equals polon's rule (KL mass at level 1) in {n_polon}, the k largest eigenvalues in {n_top}")

    # (4) the diagonal: fixed point D <- D diag(YC) with (K, ℓ) re-solved at a FIXED basis; convexity in g = D^-1/2
    th = th0.clone()
    vals, gn = [], []
    for it in range(200):
        g = (-0.5 * th).exp()
        Cc = Cbar * g.unsqueeze(1) * g.unsqueeze(0)
        Kc = ((Cc @ U0) * U0).sum(0)
        ellc = (Cc.diagonal().sum() - Kc.sum()) / (d - k)
        Y = torch.eye(d, dtype=dt) / ellc + (U0 * (1.0 / Kc - 1.0 / ellc)) @ U0.T
        a = (Y @ Cc).diagonal()
        vals.append(crit(th, U0, 1.0 / Kc, 1.0 / ellc, Cbar).item())
        gn.append((a - 1).abs().max().item())
        th = th + a.log()
    check("diagonal fixed point D <- D diag(YC): max |(YC)_jj - 1| after 200 sweeps", gn[-1], 1e-8)
    ninc = sum(vals[i + 1] > vals[i] + 1e-12 for i in range(len(vals) - 1))
    print(f"     K along the sweeps: {vals[0]:.4f} -> {vals[-1]:.4f}, increases in {ninc} of {len(vals) - 1} sweeps; min eig of Y∘C (convexity of K in D^-1/2): {torch.linalg.eigvalsh(Y * Cc).min().item():.2e};"
          f" entries of Y∘C below zero: {((Y * Cc) < 0).double().mean().item():.2f}")

    # (5) the surrogate: each block step against Σ_s = β Σ_model + ρ S does not raise K(.; Σ_s)
    def Kval(D, U, M, ell, Sig):
        g = D.rsqrt()
        Cc = Sig * g.unsqueeze(1) * g.unsqueeze(0)
        Y = torch.eye(d, dtype=dt) / ell + U @ (torch.linalg.inv(M) - torch.eye(k, dtype=dt) / ell) @ U.T
        return ((Y * Cc).sum() - torch.linalg.slogdet(Y)[1] + D.log().sum()).item()

    viol = dict(K=0, U=0, D=0)
    Sg = torch.diag(col.square()) + torch.outer(col, col) * 0.5 + 3.0 * (lambda B: B @ B.T)(torch.randn(d, 4, dtype=dt))
    Lc = torch.linalg.cholesky(Sg)
    n_s = 200
    for trial in range(n_s):
        beta = 0.9
        D = Sg.diagonal() * torch.exp(0.2 * torch.randn(d, dtype=dt))
        g = D.rsqrt()
        lam, Vv = torch.linalg.eigh(Sg * g.unsqueeze(1) * g.unsqueeze(0))
        U = torch.linalg.qr(Vv[:, d - k:] + 0.1 * torch.randn(d, k, dtype=dt)).Q
        M = torch.diag(lam[d - k:] * torch.exp(0.1 * torch.randn(k, dtype=dt)))
        ell = lam[:d - k].mean().item()
        Zs = (torch.randn(r, d, dtype=dt) @ Lc.T) / math.sqrt(r)
        Sig = beta * (D.sqrt().unsqueeze(1) * (ell * torch.eye(d, dtype=dt) + U @ (M - ell * torch.eye(k, dtype=dt)) @ U.T) * D.sqrt().unsqueeze(0)) + (1 - beta) * Zs.T @ Zs
        k0 = Kval(D, U, M, ell, Sig)
        for blocks in ("Kl", "U", "D"):
            st = dict(D=D.clone(), U=U.clone(), M=M.clone(), ell=ell, n=0, step_sq=0.0)
            adf_step(st, Zs, beta, "UKlD" if blocks != "Kl" else "Kl")
            if blocks == "Kl":
                viol["K"] += Kval(D, U, st["M"], st["ell"], Sig) > k0 + 1e-10
            elif blocks == "U":
                viol["U"] += Kval(D, st["U"], M, ell, Sig) > k0 + 1e-10
            else:
                viol["D"] += Kval(st["D"], U, M, ell, Sig) > k0 + 1e-10
    print(f"     one-step target Σ_s = β Σ_model + ρ S ({n_s} random states, β = 0.9): K(.; Σ_s) raised by the (M, ℓ) step in {viol['K']}, the U power step in {viol['U']}, the D step in {viol['D']}")
    ok = ok and viol["K"] == 0 and viol["U"] == 0

    # (6) self term: stationary Gaussian rows, the rule with every statistic at the pre-block parameters (jacobi)
    #     against the core evaluated at the block's own updated basis (gs)
    lamS = torch.linalg.eigvalsh(Sg)
    print(f"     Monte Carlo, d = {d}, k = {k}, r = {r}, β = 0.98, 6000 updates (last 3000 averaged), rows ~ N(0, Σ / r):")
    for name, (blocks, order, ust) in (("jacobi", ("UKlD", "jacobi", "pow")), ("gs", ("UKlD", "gs", "pow")), ("jacobi newton", ("UKlD", "jacobi", "newton"))):
        gen = torch.Generator().manual_seed(2)
        D = Sg.diagonal().clone()
        g = D.rsqrt()
        lam, Vv = torch.linalg.eigh(Sg * g.unsqueeze(1) * g.unsqueeze(0))
        st = dict(D=D, U=Vv[:, d - k:].clone(), M=torch.diag(lam[d - k:]), ell=lam[:d - k].mean().item(), n=0, step_sq=0.0)
        accs = dict(ratio=0.0, cal=0.0, ell=0.0, kex=0.0)
        nb = 0
        for s in range(6000):
            Zs = (torch.randn(r, d, generator=gen, dtype=dt) @ Lc.T) / math.sqrt(r)
            adf_step(st, Zs, 0.98, blocks, order, ust)
            if s >= 3000:
                g = st["D"].rsqrt()
                Cc = Sg * g.unsqueeze(1) * g.unsqueeze(0)
                Mt = st["U"].T @ Cc @ st["U"]
                accs["ratio"] += (st["M"].diagonal().sum() / Mt.diagonal().sum()).item()
                accs["ell"] += st["ell"] / ((Cc.diagonal().sum() - Mt.diagonal().sum()) / (d - k)).item()
                D_, w_, U_, W_ = member(st)
                Y = w_ * torch.eye(d, dtype=dt) + U_ @ W_ @ U_.T
                accs["cal"] += ((Y * Cc).sum() / d).item()
                accs["kex"] += (((Y * Cc).sum() - torch.linalg.slogdet(Y)[1] + st["D"].log().sum() - d - lamS.log().sum()) / d).item()
                nb += 1
        print(f"       {name:14s} tr(M) / tr(UᵀCU) {accs['ratio'] / nb:.4f}   ℓ / [tr(PC)/(d-k)] {accs['ell'] / nb:.4f}   tr(XΣ)/d {accs['cal'] / nb:.4f}   (K - K_dense)/d {accs['kex'] / nb:.4f}")
    bo, tr_ = batch_k1(Sg, Sg.diagonal().clone(), k, "kl", 50, dt)
    print(f"       batch optimum of the family on Σ: (K - K_dense)/d {tr_[-1]['excess_per_d']:.4f} (at D = diag Σ: {tr_[0]['excess_per_d']:.4f}), bottom directions retained {tr_[-1]['n_bottom']}")
    print("ONLINE_LINEAR_SELFTEST_OK" if ok else "ONLINE_LINEAR_SELFTEST_FAILED", flush=True)
    return ok


def main_fresh(a):
    """Directions from the running average at a refresh (polon's sketch pair), every scalar and the diagonal from the
    criterion's linear conditions on the blocks that arrived AFTER the refresh (independent of U):
      fresh_a   K_i = u_iᵀ C_f u_i, ℓ = tr(P C_f) / (d - k) at polon's diagonal D0 (C_f the fresh blocks' average)
      fresh_b1 / fresh_b8   + 1 / 8 fixed-point sweeps D <- D diag(Y C_f) at the FIXED matrix U (K, ℓ re-solved each sweep)
      ins_b8    the same sweeps with the diagonal condition on the whole running average (in-sample for U), K, ℓ fresh
    At --dstep: the diagonal each criterion picks at the SAME fixed basis (exact top-k of pooled streams 0-3 at D0):
    D_K by the fixed point on the pooled average, D_J by L-BFGS on the cross objective ({0,1} | {2,3}); 2 x 2 of
    diagonal x weights scored on the held-out pair."""
    from dmm_derived import NS, ROWS, Sketch
    from dmm_replay import due
    from family_cross_optimum import jx
    from lora_playground import metric_conditions as mc
    from lora_playground.warm_sketch import probe_columns
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows or ROWS, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    p_, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** NS
    steps = sorted(int(x) for x in a.steps.split(","))
    edt = torch.float64 if d <= 2048 else torch.float32
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    sk = Sketch(d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 2), dev, U0, G0, "top")
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    F = torch.zeros(d, d, device=dev)
    wsum, n_fresh, last_fit, basis, eig = 0.0, 0, None, None, None
    dj = {}
    pj = os.path.join(a.dirs_dir, f"{a.side}_s0.json")
    if os.path.exists(pj):
        dj = {x["step"]: x["J"] for x in json.load(open(pj))["rows"]}
    out = dict(side=a.side, d=d, k=k, r=r, cb=cb, rows=[])

    def coords():
        Tb = sum(T[:3]) / 3
        tau = Tb.diagonal().amax()
        return Tb, tau, Tb.diagonal() / tau + a.delta

    def held(Tm, tau):
        M = mc.sym(Tm / tau).double()
        M.diagonal().add_(a.delta)
        return M

    def kl_scalars(Cw, U):
        """(K, ℓ, C U) of the criterion at basis U against the whitened matrix Cw (fp64)."""
        CU = Cw @ U
        K = (U * CU).sum(0).clamp_min(1e-10)
        return K, ((Cw.diagonal().sum() - K.sum()) / (d - k)).item(), CU

    def kl_scalars_t(Cw, U):
        CU = Cw @ U
        K = (U * CU).sum(0).clamp_min(1e-10)
        return K, (Cw.diagonal().sum() - K.sum()) / (d - k), CU

    def sweeps(Cfit, Ccond, D0_, U, n_sw):
        """n_sw fixed-point sweeps of the diagonal condition on Ccond at fixed U, (K, ℓ) from Cfit each sweep.
        Cfit, Ccond: unwhitened fp64 (units of T / τ). Returns (D, K, ℓ)."""
        Ud = U.double()
        if n_sw > 1:
            # the exact minimizer over D at fixed U with (K, ℓ) at their closed forms inside: L-BFGS on the concentrated
            # criterion Σ log D + (d - k) log ℓ(D) + Σ log K_i(D) (statistics of Ccond), then (K, ℓ) from Cfit
            th = torch.zeros(d, dtype=torch.float64, device=dev, requires_grad=True)
            opt = torch.optim.LBFGS([th], lr=1.0, max_iter=n_sw, max_eval=2 * n_sw, history_size=20, tolerance_grad=1e-9,
                                    tolerance_change=0.0, line_search_fn="strong_wolfe")
            vals = []

            def closure():
                opt.zero_grad()
                g = D0_.double().rsqrt() * (-0.5 * th).exp()
                K, ell, _ = kl_scalars_t(Ccond * g.unsqueeze(1) * g.unsqueeze(0), Ud)
                v = (th.sum() + (d - k) * ell.log() + K.log().sum()) / d
                v.backward()
                vals.append(v.item())
                return v

            opt.step(closure)
            D = D0_.double() * th.detach().exp()
            g = D.rsqrt()
            K, ell, _ = kl_scalars(Cfit * g.unsqueeze(1) * g.unsqueeze(0), Ud)
            sweeps.last = dict(conc_start=vals[0], conc_end=min(vals), n_eval=len(vals))
            return D, K, ell
        D = D0_.double().clone()
        for it in range(n_sw + 1):
            g = D.rsqrt()
            K, ell, CU = kl_scalars(Cfit * g.unsqueeze(1) * g.unsqueeze(0), Ud)
            if it == n_sw:
                return D, K, ell
            if Ccond is not Cfit:
                Cc = Ccond * g.unsqueeze(1) * g.unsqueeze(0)
                CU = Cc @ Ud
                dg = Cc.diagonal()
            else:
                dg = Cfit.diagonal() * g * g
            av = dg / ell + ((CU * (1.0 / K - 1.0 / ell)) * Ud).sum(1)
            D = D * av.clamp(1e-3, 1e3)
            D = D.clamp_min(1e-10 * D.max())

    for t in range(1, steps[-1] + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if s < 3:
            sk.observe(Z, t, cb)
            if basis is not None:
                be = cb ** (t - last_fit)
                F.mul_(be).addmm_(Z.T, Z, alpha=1.0 - be)
                wsum = be * wsum + 1.0 - be
                n_fresh += 1
            last_fit = t
        if due(t, every, warm) and sk.seen:
            sk.refresh(raws[t - 1], t)
            if t >= a.start:
                basis = dict(U=sk.U.clone(), K=sk.K.clone(), step=t)
                F.zero_()
                wsum, n_fresh = 0.0, 0
                Tb, tau, Dp = coords()
                sp = Dp.rsqrt()
                lam, V = torch.linalg.eigh(mc.sym((Tb / tau) * sp.unsqueeze(1) * sp.unsqueeze(0)).to(edt))
                eig = dict(lam=lam.double().clamp_min(1e-12), V=V.float(), Dp=Dp.clone(), tau=tau.clone(), step=t)
                del lam, V
        if t not in steps or basis is None:
            continue
        ts = time.time()
        Tb, tau, Dp = coords()
        T4, T5 = held(T[4], tau), held(T[5], tau)
        off = Dp.double().log().mean().item()
        deb = 1.0 - cb ** t
        S = lambda D, w, U, W: score(T4, T5, D, w, U, W, off)
        U, Kp = basis["U"], basis["K"].double()
        Ud = U.double()
        row = dict(step=t, basis_step=basis["step"], n_fresh=n_fresh, m={}, info={},
                   ref={key: dj.get(t, {}).get(src) for key, src in (("polon", "polon"), ("polon_level", "fam_fwd"), ("d1_nm", "d1_nm"), ("d1_nm_dep", "d1_nm_dep"))})
        row["m"]["polon"] = S(Dp, 1.0, U, torch.diag(1.0 / Kp - 1.0))
        R0 = held(Tb, tau)
        sp = Dp.double().rsqrt()
        Kin, ell_in, RU = kl_scalars(R0 * sp.unsqueeze(1) * sp.unsqueeze(0), Ud)
        row["m"]["insample_kl"] = S(Dp, 1.0 / ell_in, U, torch.diag(1.0 / Kin - 1.0 / ell_in))
        h = ((R0.diagonal() * sp * sp) - 2.0 * (Ud * RU).sum(1) + ((Ud @ (Ud.T @ RU)) * Ud).sum(1)).clamp_min(1e-12)
        p1 = h.log() - h.log().mean()
        slope = lambda D: (lambda ld: (((ld - ld.mean()) @ p1) / (p1 @ p1)).item())((D.double() / Dp.double()).log())
        row["info"]["insample_kl"] = dict(ell=ell_in, K_over_ell_min=(Kin.min() / ell_in).item(), K_over_ell_median=(Kin.median() / ell_in).item())
        del RU
        if n_fresh >= 1:
            Cf = mc.sym(F / wsum * deb / tau).double()
            Cf.diagonal().add_(a.delta)
            g = Dp.double().rsqrt()
            Kf, ell_f, _ = kl_scalars(Cf * g.unsqueeze(1) * g.unsqueeze(0), Ud)
            row["m"]["fresh_a"] = S(Dp, 1.0 / ell_f, U, torch.diag(1.0 / Kf - 1.0 / ell_f))
            row["m"]["fresh_level_polonK"] = S(Dp, 1.0 / ell_f, U, torch.diag(1.0 / Kp - 1.0 / ell_f))
            row["info"]["fresh_a"] = dict(ell=ell_f, n_K_below_ell=int((Kf < ell_f).sum()), K_over_ell_min=(Kf.min() / ell_f).item(), K_over_ell_median=(Kf.median() / ell_f).item(),
                                          fresh_over_insample_K_median=(Kf / Kin).median().item(), fresh_over_polon_K_median=(Kf / Kp).median().item())
            for nm, Cc, nsw in (("fresh_b1", Cf, 1), ("fresh_b8", Cf, 40), ("ins_b8", R0, 40)):
                Dn, Kn, elln = sweeps(Cf, Cc, Dp, U, nsw)
                row["m"][nm] = S(Dn, 1.0 / elln, U, torch.diag(1.0 / Kn - 1.0 / elln))
                row["info"][nm] = dict(ell=elln, logD_std=(Dn / Dp.double()).log().std().item(), slope_on_logh=slope(Dn), n_K_below_ell=int((Kn < elln).sum()))
                if nsw > 1:
                    row["info"][nm].update(conc_drop=sweeps.last["conc_start"] - sweeps.last["conc_end"], n_eval=sweeps.last["n_eval"])
            # selection: the criterion's exact scan over the eigenvectors of the running average at the refresh, with the
            # in-sample eigenvalues and with the fresh Rayleigh quotients of the same vectors
            if eig is not None and eig["step"] == basis["step"]:
                ge = (eig["Dp"] * eig["tau"]).double().rsqrt() * math.sqrt(tau.item())      # refresh coordinates, current units
                Vd = eig["V"].double()
                q = ((Cf * ge.unsqueeze(1) * ge.unsqueeze(0)) @ Vd * Vd).sum(0).clamp_min(1e-12)   # fresh Rayleigh quotients, order of lam (ascending)
                lam = eig["lam"]

                def scan(x):
                    c1 = torch.cat([x.new_zeros(1), x.cumsum(0)])
                    c2 = torch.cat([x.new_zeros(1), x.log().cumsum(0)])
                    js = torch.arange(k + 1, device=x.device)
                    j = int(((d - k) * ((c1[js + d - k] - c1[js]) / (d - k)).log() - (c2[js + d - k] - c2[js])).argmin())
                    return j, (x[j:j + d - k].mean()).item()

                j_in, l_in = scan(lam)
                ell_top_f = q[:d - k].mean().item()                       # fresh level of the top-k basis' complement
                fmass = lambda x: x - 1 - x.log()
                selq = torch.argsort(fmass(q / ell_top_f), descending=True)[:k]
                rec = dict(insample_bottom_retained=j_in, insample_level=l_in, fresh_level_of_topk_complement=ell_top_f,
                           fresh_klmass_topk_from_insample_bottom_half=int((selq < d // 2).sum()),
                           fresh_klmass_topk_overlap_with_insample_topk=int((selq >= d - k).sum()))
                if j_in > 0:
                    rec.update(bottom_set_insample_lam_over_level_median=(lam[:j_in] / l_in).median().item(),
                               bottom_set_fresh_q_over_fresh_level_median=(q[:j_in] / ell_top_f).median().item())
                rec.update(bottom_k_insample_lam_over_level_median=(lam[:k] / lam[:d - k].mean()).median().item(),
                           bottom_k_fresh_q_over_fresh_level_median=(q[:k] / ell_top_f).median().item(),
                           top_k_insample_lam_over_level_median=(lam[d - k:] / lam[:d - k].mean()).median().item(),
                           top_k_fresh_q_over_fresh_level_median=(q[d - k:] / ell_top_f).median().item())
                row["selection"] = rec
                del Vd
            del Cf
        del R0
        if t == a.dstep:
            # ---- the diagonal each criterion picks at one fixed basis
            Tp = sum(T[:4]) / 4
            Rp = held(Tp, tau)
            lamp, Vp = torch.linalg.eigh((Rp * sp.unsqueeze(1) * sp.unsqueeze(0)).to(edt))
            Vk, lk = Vp[:, d - k:].float().contiguous(), lamp[d - k:].double()
            del Vp
            Vkd = Vk.double()
            Kq, ellq, RU = kl_scalars(Rp * sp.unsqueeze(1) * sp.unsqueeze(0), Vkd)
            hq = ((Rp.diagonal() * sp * sp) - 2.0 * (Vkd * RU).sum(1) + ((Vkd @ (Vkd.T @ RU)) * Vkd).sum(1)).clamp_min(1e-12)
            q1 = hq.log() - hq.log().mean()
            del RU
            D_K, K_K, ell_K = sweeps(Rp, Rp, Dp, Vk, 80)
            dk_fit = dict(sweeps.last)
            wh = lambda Tm: ((mc.sym(Tm / tau)).float() * Dp.rsqrt().unsqueeze(1) * Dp.rsqrt().unsqueeze(0)) + torch.diag(a.delta / Dp)
            Ca, Cb = wh((T[0] + T[1]) / 2), wh((T[2] + T[3]) / 2)

            def jfit(a0, g0, free_a, iters=120):
                av, gv = a0.clone().requires_grad_(free_a), g0.clone().requires_grad_(True)
                opt = torch.optim.LBFGS(([av] if free_a else []) + [gv], lr=1.0, max_iter=iters, max_eval=iters * 2, history_size=20,
                                        tolerance_grad=0.0, tolerance_change=0.0, line_search_fn="strong_wolfe")

                def closure():
                    opt.zero_grad()
                    j = jx(Ca, Cb, (av, 1.0, Vk, torch.diag(gv.exp() - 1.0)))
                    j.backward()
                    return j

                opt.step(closure)
                return av.detach(), gv.detach()

            zero = torch.zeros(d, device=dev)
            comp = lamp[:d - k].double().clamp_min(0)
            g_init = (torch.log(comp.square().sum() / comp.sum()) - lk.log()).float()
            _, g_D0 = jfit(zero, g_init, False)
            a_J, g_J = jfit(zero, g_D0, True)
            a_K = -(D_K / Dp.double()).log().float()
            _, g_DK = jfit(a_K, g_D0, False)
            D_J = Dp.double() * (-a_J.double()).exp()
            gJ = D_J.rsqrt()
            K_DJ, ell_DJ, _ = kl_scalars(Rp * gJ.unsqueeze(1) * gJ.unsqueeze(0), Vkd)
            lJ, lK = -a_J.double(), (D_K / Dp.double()).log()
            lJ, lK = lJ - lJ.mean(), lK - lK.mean()
            jw = lambda gv: torch.diag(gv.double().exp() - 1.0)
            kw = lambda K, ell: torch.diag(1.0 / K - 1.0 / ell)
            row["diag_conflict"] = dict(D_K_fit=dk_fit,
                slope_logh=dict(D_K=((lK @ q1) / (q1 @ q1)).item(), D_J=((lJ @ q1) / (q1 @ q1)).item()),
                logstd=dict(D_K=lK.std().item(), D_J=lJ.std().item()), corr_DK_DJ=torch.corrcoef(torch.stack([lK, lJ]))[0, 1].item(),
                r2_on_logh=dict(D_K=torch.corrcoef(torch.stack([lK, q1]))[0, 1].square().item(), D_J=torch.corrcoef(torch.stack([lJ, q1]))[0, 1].square().item()),
                scores={"D0|Kw": S(Dp, 1.0 / ellq, Vk, kw(Kq, ellq)), "D0|Jw": S(Dp, 1.0, Vk, jw(g_D0)),
                        "D_K|Kw": S(D_K, 1.0 / ell_K, Vk, kw(K_K, ell_K)), "D_K|Jw": S(D_K, 1.0, Vk, jw(g_DK)) if bool(torch.isfinite(g_DK).all()) else None,
                        "D_J|Kw": S(D_J, 1.0 / ell_DJ, Vk, kw(K_DJ, ell_DJ)), "D_J|Jw": S(D_J, 1.0, Vk, jw(g_J))})
            dc = row["diag_conflict"]
            print(f"   diagonal at fixed top-{k} of pooled 0-3 (step {t}): slope on log h  D_K {dc['slope_logh']['D_K']:+.2f} (log-std {dc['logstd']['D_K']:.3f}, R² {dc['r2_on_logh']['D_K']:.2f})  "
                  f"D_J {dc['slope_logh']['D_J']:+.2f} (log-std {dc['logstd']['D_J']:.3f}, R² {dc['r2_on_logh']['D_J']:.2f})  corr(log D_K, log D_J) {dc['corr_DK_DJ']:+.2f}", flush=True)
            print(f"      D_K fit: in-sample concentrated criterion per coordinate fell by {dk_fit['conc_start'] - dk_fit['conc_end']:.4f} in {dk_fit['n_eval']} evaluations", flush=True)
            for key, v in dc["scores"].items():
                if v is None:
                    continue
                print(f"      {key:8s} J× {v['J']:.4f}  Kt {v['Kt']:+.4f}  c {v['c']:.3f}", flush=True)
            del Tp, Rp, Ca, Cb
        row["s"] = time.time() - ts
        out["rows"].append(row)
        print(f"## {a.side} step {t} basis of step {basis['step']} fresh updates {n_fresh} [{row['s']:.0f}s, total {time.time() - t0:.0f}s] ref polon {row['ref']['polon']} polon+level {row['ref']['polon_level']} d1_nm_dep {row['ref']['d1_nm_dep']}", flush=True)
        for nm, v in row["m"].items():
            inf = row["info"].get(nm, {})
            extra = "".join(f" {key} {val:.3f}" if isinstance(val, float) else f" {key} {val}" for key, val in inf.items())
            print(f"   {nm:20s} J× {v['J']:.4f}  Kt {v['Kt']:+.4f}  c {v['c']:.3f} |{extra}", flush=True)
        if "selection" in row:
            print("   selection: " + "  ".join(f"{key} {val:.3g}" for key, val in row["selection"].items()), flush=True)
        del T4, T5
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
    out["wall_s"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"ONLINE_LINEAR_FRESH_OK {a.side} rows {len(out['rows'])} of {len(steps)} wall {out['wall_s']:.0f}s", flush=True)
    sys.exit(0 if len(out["rows"]) == len(steps) else 3)


class DMean:
    """Running mean at the update's own averaging weight, debiased."""

    def __init__(self):
        self.v, self.wt = None, 0.0

    def add(self, x, g):
        self.v = x * g if self.v is None else self.v * (1 - g) + x * g
        self.wt = self.wt * (1 - g) + g
        return self.v / self.wt

    def get(self):
        return self.v / self.wt


def reexpress(st, sc):
    """The tracker state in new coordinates D' = D / sc²: covariance C' = S C S, S = diag(sc). U' = QR(S U) (column
    order kept), K' = diag(U'ᵀ S (ℓ I + U (K - ℓ) Uᵀ) S U'), ℓ' by conservation of the model's trace."""
    U, K, ell = st["U"], st["M"].diagonal(), st["ell"]
    d, k = U.shape
    SU = sc.unsqueeze(1) * U
    Q, R = torch.linalg.qr(SU)
    Un = Q * torch.sign(R.diagonal()).unsqueeze(0)
    B = (Un.T @ SU).double()
    s2 = sc.double().square()
    Kn = ell * (s2.unsqueeze(1) * Un.double().square()).sum(0) + ((B * (K - ell)) * B).sum(1)
    tr = ell * s2.sum() + ((K - ell) * SU.double().square().sum(0)).sum()
    st["U"], st["M"], st["ell"] = Un, torch.diag(Kn), ((tr - Kn.sum()) / (d - k)).item()


def main_combo(a):
    """The per-update tracker (adfd_noD: U by one orthogonal-iteration step, K_i and ℓ by the linear criterion's closed
    forms on the one-step target) in the coordinates D = D_raw exp(θ p), p = centred log h of polon's sketch pair at
    its refresh (dmm_dirs' direction d1):
      plain  θ = 0 (adfd_noD)
      v1     θ of results/dmm_dirs d1_nm, applied at the step its event set it
      v2     θ by a per-update Newton step of gain ρ on F = -N² / Q (the quadratic objective at its best scale), N, Q
             and their first two derivatives in θ from the current and the previous fit block (products of two
             different updates only), each averaged with decay β; Y fixed inside the derivative
      v3     v2 with the level and one scale of the weights from the quadratic objective's two-atom normal equations
             (the note's (6)) on the same cross-step statistics, in place of the trace-conserving mean
    When θ or p changes the tracker state is re-expressed in the new coordinates (`reexpress`), not re-seeded."""
    from dmm_derived import NS, ROWS, Sketch
    from dmm_replay import due
    from dmm_residual import leftover_h
    from lora_playground import metric_conditions as mc
    from lora_playground.warm_sketch import probe_columns
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows or ROWS, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    p_, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** NS
    steps = sorted(int(x) for x in a.steps.split(","))
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    sk = Sketch(d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 2), dev, U0, G0, "top")
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    jd = json.load(open(os.path.join(a.dirs_dir, f"{a.side}_s0.json")))
    dj = {x["step"]: x["J"] for x in jd["rows"]}
    sched = sorted((e["step"], float(e["theta"][0])) for e in jd["events"] if e["pipe"] == "d1_nm")
    prev = {}
    pon = os.path.join(os.path.dirname(os.path.abspath(a.out)), f"{a.side}.json")
    if os.path.exists(pon):
        prev = {x["step"]: x for x in json.load(open(pon))["rows"]}
    out = dict(side=a.side, d=d, k=k, r=r, cb=cb, theta_schedule_v1=sched, rows=[], theta_traj={})
    states, pvec, last_fit, Zprev = {}, None, None, None
    one = torch.ones(d, device=dev)

    def coords():
        Tb = sum(T[:3]) / 3
        tau = Tb.diagonal().amax()
        return Tb, tau, Tb.diagonal() / tau + a.delta

    def held(Tm, tau):
        M = mc.sym(Tm / tau).double()
        M.diagonal().add_(a.delta)
        return M

    def set_m(st, m_new):
        if bool((m_new - st["m"]).abs().max() > 0):
            reexpress(st, (st["m"] / m_new).sqrt())
            st["m"] = m_new

    def yparts(st):
        """(w, diagonal W) of the deployed Y = w I + U diag(W) Uᵀ."""
        Kd = st["M"].diagonal()
        w = st.get("wq") or 1.0 / st["ell"]
        return w, (st.get("kq", 1.0) / Kd - w)

    def cross(st, Zs, Zt):
        """N, Q of the deployed Y and their first two derivatives in θ (D -> D exp(θ p)) from two different blocks,
        and the linear / quadratic statistics of the two-atom level system."""
        w, Wd = yparts(st)
        Wf = Wd.float()
        U = st["U"]
        th = torch.zeros((), device=dev, requires_grad=True)
        e = torch.exp(-0.5 * th * pvec)
        A, B = Zs * e, Zt * e
        YA = w * A + ((A @ U) * Wf) @ U.T
        YB = w * B + ((B @ U) * Wf) @ U.T
        N = 0.5 * ((YA * A).sum() + (YB * B).sum())
        Q = (YA @ B.T).square().sum()
        N1, = torch.autograd.grad(N, th, create_graph=True)
        N2, = torch.autograd.grad(N1, th, retain_graph=True)
        Q1, = torch.autograd.grad(Q, th, create_graph=True)
        Q2, = torch.autograd.grad(Q1, th)
        with torch.no_grad():
            Vs, Vt = (Zs @ U).double(), (Zt @ U).double()
            Ki = 1.0 / st["M"].diagonal()
            G = (Zs @ Zt.T).double() - Vs @ Vt.T
            lev = torch.stack([0.5 * (Zs.double().square().sum() + Zt.double().square().sum() - Vs.square().sum() - Vt.square().sum()),
                               0.5 * ((Vs.square() * Ki).sum() + (Vt.square() * Ki).sum()),
                               G.square().sum(), ((Vs * Ki).T @ G @ Vt).diagonal().sum(), ((Vs * Ki) @ Vt.T).square().sum()])
        return torch.stack([N.detach(), N1.detach(), N2.detach(), Q.detach(), Q1.detach(), Q2.detach()]).double(), lev

    for t in range(1, steps[-1] + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if s < 3:
            sk.observe(Z, t, cb)
            if states:
                be = cb ** (t - last_fit)
                rho = 1.0 - be
                for nm, st in states.items():
                    Dfull = st["Db"] * st["m"]
                    if nm in ("v2", "v3") and Zprev is not None:
                        g = Dfull.rsqrt()
                        nq, lev = cross(st, Zprev * g, Z * g)
                        qb = st["nq"].add(nq, rho)
                        N_, N1, N2, Q_, Q1, Q2 = [x.item() for x in qb]
                        u1, u2 = 2 * N_ * N1, 2 * N1 * N1 + 2 * N_ * N2
                        F1 = -(u1 * Q_ - N_ * N_ * Q1) / Q_ ** 2
                        F2 = -(u2 * Q_ - N_ * N_ * Q2) / Q_ ** 2 + 2 * Q1 * (u1 * Q_ - N_ * N_ * Q1) / Q_ ** 3
                        g_t = -(2 * N_ * nq[1].item() * Q_ - N_ * N_ * nq[4].item()) / Q_ ** 2
                        st["g_hist"].append(g_t / max(abs(F2), 1e-30))
                        st["n_negcurv"] += int(F2 <= 0)
                        dth = max(-0.1, min(0.1, -rho * F1 / max(abs(F2), 1e-30)))
                        st["n_clip"] += int(abs(-rho * F1 / max(abs(F2), 1e-30)) > 0.1)
                        st["theta"] += dth
                        if nm == "v3":
                            lb = st["lev"].add(lev, rho)
                            a_, f_, b_, e_, g_ = [x.item() for x in lb]
                            det = b_ * g_ - e_ * e_
                            wq, kq = (a_ * g_ - f_ * e_) / det, (b_ * f_ - e_ * a_) / det
                            if det > 0 and wq > 0 and kq > 0:
                                st["wq"], st["kq"] = wq, kq
                            else:
                                st["n_levfail"] += 1
                        set_m(st, torch.exp(st["theta"] * pvec))
                        Dfull = st["Db"] * st["m"]
                    st["D"] = Dfull
                    adf_step(st, Z, be, "UKld", "jacobi", "orth")
                    Dn = be * st["Db"] + rho * Z.square().sum(0)
                    st["Db"] = Dn.clamp_min(1e-8 * Dn.max())
                    out["theta_traj"].setdefault(nm, []).append((t, st["theta"]))
            last_fit, Zprev = t, Z
        if due(t, every, warm) and sk.seen:
            sk.refresh(raws[t - 1], t)
            if t >= 32:
                Tb, tau, Dp = coords()
                R0 = mc.sym(Tb / tau)
                R0.diagonal().add_(a.delta)
                sp = Dp.rsqrt()
                h = leftover_h(R0 * sp.unsqueeze(1) * sp.unsqueeze(0), sk.U)
                pvec = h.log() - h.log().mean()
                del R0
                for st in states.values():
                    set_m(st, torch.exp(st["theta"] * pvec))
        if t == a.start:
            _, tau, Dp = coords()
            for nm in ("plain", "v1", "v2", "v3"):
                states[nm] = dict(Db=(tau * Dp / (1.0 - cb ** t)).clone(), m=one.clone(), U=sk.U.clone(), M=torch.diag(sk.K.double()), ell=1.0, n=0, step_sq=0.0,
                                  theta=0.0, nq=DMean(), lev=DMean(), g_hist=[], n_negcurv=0, n_clip=0, n_levfail=0)
        if "v1" in states:
            th1 = max([x for x in sched if x[0] <= t], default=(0, 0.0))[1]
            if th1 != states["v1"]["theta"]:
                states["v1"]["theta"] = th1
                set_m(states["v1"], torch.exp(th1 * pvec))
        if t not in steps:
            continue
        ts = time.time()
        Tb, tau, Dp = coords()
        T4, T5 = held(T[4], tau), held(T[5], tau)
        off = Dp.double().log().mean().item()
        deb = 1.0 - cb ** t
        row = dict(step=t, m={}, info={}, ref=dict(polon=dj.get(t, {}).get("polon"), polon_level=dj.get(t, {}).get("fam_fwd"), d1_nm=dj.get(t, {}).get("d1_nm"),
                                                    F1=prev.get(t, {}).get("ref", {}).get("F1"), adfd_noD=(prev.get(t, {}).get("m", {}).get("adfd_noD") or {}).get("J")))
        row["m"]["polon"] = score(T4, T5, Dp, 1.0, sk.U, torch.diag(1.0 / sk.K - 1.0), off)
        for nm, st in states.items():
            w, Wd = yparts(st)
            row["m"][nm] = score(T4, T5, st["Db"] * st["m"] * deb / tau, w, st["U"], torch.diag(Wd), off)
            gh = torch.tensor(st["g_hist"][-40:]) if len(st["g_hist"]) >= 8 else None
            row["info"][nm] = dict(theta=st["theta"], ell=st["ell"], wq=st.get("wq"), kq=st.get("kq"), n_negcurv=st["n_negcurv"], n_clip=st["n_clip"], n_levfail=st["n_levfail"],
                                   theta_se=None if gh is None else (gh.std() * math.sqrt(0.02 / 1.98)).item(),
                                   m_logstd=st["m"].log().std().item())
        row["s"] = time.time() - ts
        out["rows"].append(row)
        fm = lambda v: "  -  " if v is None else f"{v:.4f}"
        print(f"## {a.side} step {t} [{row['s']:.0f}s, total {time.time() - t0:.0f}s] ref polon {fm(row['ref']['polon'])} polon+level {fm(row['ref']['polon_level'])} d1_nm {fm(row['ref']['d1_nm'])} "
              f"adfd_noD {fm(row['ref']['adfd_noD'])} F1 {fm(row['ref']['F1'])}", flush=True)
        for nm, v in row["m"].items():
            inf = row["info"].get(nm, {})
            print(f"   {nm:6s} J× {v['J']:.4f}  Kt {v['Kt']:+.4f}  c {v['c']:.3f} | " + "  ".join(f"{k_} {fm(x) if isinstance(x, float) or x is None else x}" for k_, x in inf.items()), flush=True)
        del T4, T5
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
    out["wall_s"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"ONLINE_LINEAR_COMBO_OK {a.side} rows {len(out['rows'])} of {len(steps)} wall {out['wall_s']:.0f}s", flush=True)
    sys.exit(0 if len(out["rows"]) == len(steps) else 3)


# ------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--side")
    ap.add_argument("--rows", default=None)
    ap.add_argument("--steps", default="128,200,250,300")
    ap.add_argument("--start", type=int, default=64)
    ap.add_argument("--batch_it", type=int, default=4)
    ap.add_argument("--no_batch", action="store_true")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--delta", type=float, default=1e-8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dirs_dir", default="results/dmm_dirs")
    ap.add_argument("--floor_dir", default="results/family_floor")
    ap.add_argument("--save_dir", default=SAVE)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out")
    ap.add_argument("--mode", default="online", choices=("online", "fresh", "combo"))
    ap.add_argument("--dstep", type=int, default=250)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.mode == "fresh":
        return main_fresh(a)
    if a.mode == "combo":
        return main_combo(a)
    from dmm_derived import NS, ROWS, Sketch
    from dmm_replay import due
    from lora_playground import metric_conditions as mc
    from lora_playground.warm_sketch import probe_columns
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows or ROWS, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    p_, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** NS
    steps = sorted(int(x) for x in a.steps.split(","))
    edt = torch.float64 if d <= 2048 else torch.float32
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    sk = Sketch(d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 2), dev, U0, G0, "top")
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    dj = {}
    pj = os.path.join(a.dirs_dir, f"{a.side}_s0.json")
    if os.path.exists(pj):
        dj = {x["step"]: x["J"] for x in json.load(open(pj))["rows"]}
    names = [x for x in a.variants.split(",") if x]
    states, last_fit, snaps = {}, None, {}
    out = dict(side=a.side, d=d, k=k, r=r, cb=cb, start=a.start, variants={nm: VARIANTS[nm] for nm in names}, rows=[], timing={})
    eyek = torch.eye(k, dtype=torch.float64, device=dev)

    def coords():
        Tb = sum(T[:3]) / 3
        tau = Tb.diagonal().amax()
        return Tb, tau, Tb.diagonal() / tau + a.delta

    def held(Tm, tau):
        M = mc.sym(Tm / tau).double()
        M.diagonal().add_(a.delta)
        return M

    for t in range(1, steps[-1] + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if s < 3:
            tu = time.time()
            sk.observe(Z, t, cb)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            out["timing"].setdefault("polon_sketch_update", []).append(time.time() - tu)
            for nm, st in states.items():
                tu = time.time()
                if st.get("dead"):
                    continue
                try:
                    adf_step(st, Z, cb ** (t - last_fit), *VARIANTS[nm])
                except torch.linalg.LinAlgError:
                    st["dead"] = True
                    continue
                if nm == "adf_newton":
                    ev = torch.linalg.eigvalsh(st["M"])
                    st["min_gap"] = min(st.get("min_gap", float("inf")), (ev.min() / st["ell"]).item())
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                out["timing"].setdefault(nm, []).append(time.time() - tu)
            last_fit = t
        if due(t, every, warm) and sk.seen:
            sk.refresh(raws[t - 1], t)
        if t == a.start:
            _, tau, Dp = coords()
            for nm in names:           # polon's state, on the scale of the debiased running average
                states[nm] = dict(D=(tau * Dp / (1.0 - cb ** t)).clone(), U=sk.U.clone(), M=torch.diag(sk.K.double()), ell=1.0, n=0, step_sq=0.0,
                                  U_start=sk.U.clone())
            last_fit = max(u for u in range(1, t + 1) if u % NS < 3)
        if t not in steps:
            continue
        ts = time.time()
        Tb, tau, Dp = coords()
        T4, T5 = held(T[4], tau), held(T[5], tau)
        off = Dp.double().log().mean().item()
        deb = 1.0 - cb ** t
        S = lambda D, w, U, W: score(T4, T5, D, w, U, W, off)
        row = dict(step=t, m={}, info={}, ref=dict(polon=dj.get(t, {}).get("polon"), polon_level=dj.get(t, {}).get("fam_fwd"), d1_nm=dj.get(t, {}).get("d1_nm")))
        row["m"]["polon"] = S(Dp, 1.0, sk.U, torch.diag(1.0 / sk.K - 1.0))
        R0 = held(Tb, tau)
        sp = Dp.double().rsqrt()
        R0w = R0 * sp.unsqueeze(1) * sp.unsqueeze(0)
        Ud = sk.U.double()
        RU = R0w @ Ud
        kq = (Ud * RU).sum(0)
        ell_p = ((R0w.diagonal().sum() - kq.sum()) / (d - k)).item()
        row["m"]["polon_kl_level"] = S(Dp, 1.0 / ell_p, sk.U, torch.diag(1.0 / sk.K.double() - 1.0 / ell_p))
        row["m"]["polon_kl_level_rq"] = S(Dp, 1.0 / ell_p, sk.U, torch.diag(1.0 / kq - 1.0 / ell_p))
        h = (R0w.diagonal() - 2.0 * (Ud * RU).sum(1) + ((Ud @ (Ud.T @ RU)) * Ud).sum(1)).clamp_min(1e-12)
        p1 = h.log() - h.log().mean()
        row["info"]["polon"] = dict(ell_kl_insample=ell_p, K_min=sk.K.min().item(), K_max=sk.K.max().item(),
                                    level_quadratic_insample=None)
        del R0, R0w, RU
        for nm, st in states.items():
            if st.get("dead"):
                row["m"][nm] = None
                row["info"][nm] = dict(diverged=True, n=st["n"])
                continue
            D, w, U, W = member(st)
            if not (bool(torch.isfinite(U).all()) and bool(torch.isfinite(W).all()) and bool(torch.isfinite(D).all()) and st["ell"] > 0):
                row["m"][nm] = None
                row["info"][nm] = dict(diverged=True, n=st["n"])
                continue
            Du = D * deb / tau                               # the units of T / τ
            row["m"][nm] = S(Du, w, U, W)
            ev = torch.linalg.eigvalsh(st["M"])
            ld = (Du / Dp).log().double()
            ld = ld - ld.mean()
            row["info"][nm] = dict(n=st["n"], ell=st["ell"], M_eig_over_ell=[(ev.min() / st["ell"]).item(), (ev.median() / st["ell"]).item(), (ev.max() / st["ell"]).item()],
                                   logD_vs_D0_std=ld.std().item(), slope_on_logh=((ld @ p1) / (p1 @ p1)).item(),
                                   corr_logh=torch.corrcoef(torch.stack([ld, p1]))[0, 1].item() if ld.std() > 0 else 0.0,
                                   overlap_polon=((U.T @ sk.U).square().sum() / k).item(), overlap_start=((U.T @ st["U_start"]).square().sum() / k).item(),
                                   orth_err=(U.T @ U - eyek.float()).abs().max().item(), step_sq_mean=st["step_sq"] / max(st["n"], 1),
                                   newton_min_gap=st.get("min_gap"))
        for tag in ("", "_p3"):
            pth = os.path.join(a.save_dir, f"{a.side}_step{t}{tag}.pt")
            if not os.path.exists(pth):
                continue
            sv = torch.load(pth, map_location=dev, weights_only=False)
            F1, F0 = sv["F1"], sv["F0"]
            row["m"]["F1" + tag] = S(F1["D"], 1.0, F1["U"], torch.diag(1.0 / F1["K"] - 1.0))
            G = F0["G"].double()
            row["m"]["F0" + tag] = S(sv["D0"] * (-F0["a"]).exp(), 1.0, F0["G"], -torch.linalg.inv(torch.eye(G.shape[1], dtype=torch.float64, device=dev) + G.T @ G))
            row["ref"]["F1" + tag], row["ref"]["F0" + tag] = F1["score"], F0["score"]
            al = sv["alg"]
            row["m"]["alg" + tag] = S(al["D"], 1.0, al["U"], torch.diag(1.0 / al["K"] - 1.0))
            del sv
        # hindsight weights on each basis: (M, ℓ) = the criterion's closed form on the HELD-OUT average at the member's
        # own D and U (full core "|hw", diagonal weights "|hwd"); in-sample for both scores, a ceiling per (D, U)
        Tbar = 0.5 * (T4 + T5)
        for nm in ["polon"] + [x for x in states if row["m"].get(x) is not None]:
            Dm, Um = (Dp, sk.U) if nm == "polon" else (states[nm]["D"] * deb / tau, states[nm]["U"])
            gm = Dm.double().rsqrt()
            Udd = Um.double()
            CU = (Tbar * gm.unsqueeze(1) * gm.unsqueeze(0)) @ Udd
            Mh = sym(Udd.T @ CU)
            lh = (((Tbar.diagonal() * gm * gm).sum() - Mh.diagonal().sum()) / (d - k)).item()
            row["m"][nm + "|hw"] = S(Dm, 1.0 / lh, Um, torch.linalg.inv(Mh) - eyek / lh)
            row["m"][nm + "|hwd"] = S(Dm, 1.0 / lh, Um, torch.diag(1.0 / Mh.diagonal()) - eyek / lh)
            del CU
        del Tbar
        row["s"] = time.time() - ts
        out["rows"].append(row)
        if not a.no_batch:
            snaps[t] = (Tb.clone(), T[4].clone(), T[5].clone(), tau.clone(), Dp.clone())
        fm = lambda v: "   -  " if v is None else f"{v:.4f}"
        print(f"## {a.side} step {t} [{row['s']:.0f}s, total {time.time() - t0:.0f}s]  ref: polon {fm(row['ref']['polon'])} polon+level {fm(row['ref']['polon_level'])} "
              f"F1 {fm(row['ref'].get('F1'))} F0 {fm(row['ref'].get('F0'))} F1' {fm(row['ref'].get('F1_p3'))}", flush=True)
        for nm, v in row["m"].items():
            if v is None:
                print(f"   {nm:20s} DIVERGED after {row['info'][nm]['n']} updates", flush=True)
                continue
            inf = row["info"].get(nm, {})
            extra = ""
            if "ell" in inf:
                extra = (f" | ℓ {inf['ell']:.3f} eig(M)/ℓ {inf['M_eig_over_ell'][0]:.2f} {inf['M_eig_over_ell'][1]:.2f} {inf['M_eig_over_ell'][2]:.1f} | log(D/D0) std {inf['logD_vs_D0_std']:.3f} "
                         f"slope on log h {inf['slope_on_logh']:+.2f} | overlap polon {inf['overlap_polon']:.3f} start {inf['overlap_start']:.3f} | ‖ΔU‖²/col {inf['step_sq_mean']:.1e}")
            print(f"   {nm:20s} J× {v['J']:.4f}  Kt {v['Kt']:+.4f}  c {v['c']:.3f}{extra}", flush=True)
        del T4, T5
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump({**out, "timing": {nm: sum(tl) / len(tl) for nm, tl in out["timing"].items()}}, open(a.out, "w"), indent=1)
    out["timing"] = {nm: sum(tl) / len(tl) for nm, tl in out["timing"].items()}
    print("timing per update (s): " + "  ".join(f"{nm} {v:.4f}" for nm, v in out["timing"].items()), flush=True)
    del rows, T, states
    # ---- the batch optimum of the criterion in the family, from the dense running average of the fit streams
    for t, (Tb, Th4, Th5, tau, Dp) in snaps.items():
        ts = time.time()
        T4, T5 = held(Th4, tau), held(Th5, tau)
        off = Dp.double().log().mean().item()
        Tf = mc.sym(Tb / tau)
        Tf.diagonal().add_(a.delta)
        row = next(x for x in out["rows"] if x["step"] == t)
        row["batch"] = {}
        for sel in ("top", "kl"):
            mem, trace = batch_k1(Tf, Dp, k, sel, a.batch_it, edt)
            row["batch"][sel] = trace
            for it, (D, w, U, W) in mem.items():
                nm = f"batch_{sel}_" + ("D0" if it == 0 else "Dfix")
                row["m"][nm] = score(T4, T5, D, w, U, W, off)
                print(f"   step {t} {nm:16s} J× {row['m'][nm]['J']:.4f}  Kt {row['m'][nm]['Kt']:+.4f}  c {row['m'][nm]['c']:.3f} | in-sample K/d {trace[it]['K_per_d']:+.4f} ℓ {trace[it]['ell']:.3f} "
                      f"bottom retained {trace[it]['n_bottom']} K range {trace[it]['K_min']:.2e} .. {trace[it]['K_max']:.1f} [{time.time() - ts:.0f}s]", flush=True)
            del mem
        del T4, T5, Tf
        snaps[t] = None
        json.dump(out, open(a.out, "w"), indent=1)
    out["wall_s"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)
    n_rows = len(out["rows"])
    print(f"ONLINE_LINEAR_OK {a.side} rows {n_rows} of {len(steps)} wall {out['wall_s']:.0f}s", flush=True)
    sys.exit(0 if n_rows == len(steps) else 3)


if __name__ == "__main__":
    main()
