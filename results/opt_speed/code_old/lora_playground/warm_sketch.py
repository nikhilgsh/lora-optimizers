"""Polon's warm-started Nyström sketch (LowRankCurvatureWhitenLoRA, eigh refresh core): the refresh map, a simulator
of the multi-refresh recursion under a fixed population, and the linearized steady-state theory.

Coordinates: every d-vector lives in the coordinates whitened by the diagonal Dw (the raw diagonal at the last refresh),
as polon's sketch does. Symbols (one side, width d):
  T      population metric (d x d) of the per-step statistic H = gᵀ g / r
  raw    EMA of diag(H) (polon's Q / P), Dw = raw at the last refresh
  U, K   rank-k part (d x k orthonormal, k), R̂ = I + U (K - 1) Uᵀ
  G      p fresh probe columns per refresh (Rademacher ±1/√d in production), Om = [U | G], ℓ = k + p
  Ny     the sketch, Ny <- b Ny + (1 - b) Zwᵀ (Zw Om) per sketch update, Zw = Z Dw^-1/2, Z = g / √r
  b      per-update decay (curvature_beta ** lowrank_sketch_stride), n_upd updates per refresh window,
         a = b ** n_upd the weight the re-seeded R̂ Om still carries at the next refresh

Refresh map (polon, optim.py; `refresh` below mirrors it line by line):
  X_{j+1} = a R̂_j + Σ_s w_s Ĥ_s     (Σ w_s = 1 - a; the window's statistic in the Dw_j coordinates)
  Y = X_{j+1} Om_j,  Om_j = [U_j | G_j]
  Nyström N = Y (Omᵀ Y)^-1 Yᵀ, basis Qg of range(Y) re-based to the new raw diagonal, Rayleigh-Ritz
  Kfull = Qgᵀ (N + Diag(1 - diag N)_+) Qg, k of its ℓ eigenpairs by KL score (or largest) -> U_{j+1}, K_{j+1}
  re-seed: Om_{j+1} = [U_{j+1} | G_{j+1}], Ny = R̂_{j+1} Om_{j+1}.

Linearized theory (`stationary_var`): with U_j = V_k + V_⊥ Θ_j (V population eigenvectors of R = Dw^-1/2 T Dw^-1/2,
eigenvalues λ), one refresh is one subspace-iteration step of X_{j+1} started at U_j; to first order, per pair
(m outside the top k, i inside),
  θ_{j+1} = c θ_j + (1 - a) n_j / μ_i,  c = (a K_i + (1 - a) λ_m) / μ_i,  μ_i = a K_i + (1 - a) λ_i,
n_j the window noise of the statistic, E n_mi² = λ_m λ_i / n_w (Gaussian rows, n_w the window's effective sample
size). Stationary Var θ = (1 - a)² λ_m λ_i / (n_w μ_i² (1 - c²)); exact top-k of the full EMA (n_full =
n_w (1 + a) / (1 - a)) has λ_m λ_i / (n_full (λ_i - λ_m)²). The G columns are ignored (they only help).
"""
import math

import torch


def kl_score(lam):
    return lam - 1 - lam.log()


def probe_columns(d, p, gen, kind="rademacher", dtype=torch.float32, device="cpu"):
    """p unit-norm probe columns: ±1/√d Rademacher (production, lowrank_probe=rademacher) or normalized Gaussian."""
    if p == 0:
        return torch.zeros(d, 0, dtype=dtype, device=device)
    if kind == "rademacher":
        return (torch.randint(0, 2, (d, p), generator=gen, device=device).to(dtype) * 2 - 1) * d ** -0.5
    Gn = torch.randn(d, p, generator=gen, device=device, dtype=dtype)
    return Gn / Gn.norm(dim=0, keepdim=True)


def reseed(U, K, G):
    """optim.py:8492-8498 (_refresh_write): Om = [U | G], Ny = R̂ Om with R̂ = I + U (K - 1) Uᵀ."""
    Om = torch.cat([U, G], 1)
    return Om, Om + U @ ((K - 1).unsqueeze(1) * (U.T @ Om))


def _sym(M):
    return 0.5 * (M + M.T)


def mm_diag_multiplier(Y, Om, k, cdiag, clamp=8.0):
    """One majorize-minimize step for the diagonal (maximize S1²/S2 of the leftover spectrum), estimated from the sketch
    Y = X Om, Om = [U_prev | G] (X in the current whitened coordinates, U_prev frozen, G drawn after U_prev was chosen):
      H G = P (Y_G - Y_U (U_prevᵀ G)), P = I - U_prev U_prevᵀ  ->  q_j = (d / p) Σ_c (H G)_jc²  (Rademacher ±1/√d columns),
      h_j = (P X P)_jj = cdiag_j - 2 (U ∘ Y_U)_j· 1 + (U (Uᵀ Y_U) ∘ U)_j· 1,  l_j = Σ_i U_ji²,  z = Σ q / Σ h,
      multiplier μ_j = (q_j + z² l_j) / (z (h_j + z l_j))   (D_j <- D_j μ_j; scale fixed by the caller).
    cdiag: diag of X (raw / Dw). Returns (μ clamped to [1/clamp, clamp], z, q, h, l)."""
    U, G = Om[:, :k], Om[:, k:]
    YU, YG = Y[:, :k], Y[:, k:]
    d, p = Om.shape[0], G.shape[1]
    HG = YG - YU @ (U.T @ G)
    HG = HG - U @ (U.T @ HG)
    q = (HG * HG).sum(1) * (d / p)
    h = (cdiag - 2 * (U * YU).sum(1) + ((U @ (U.T @ YU)) * U).sum(1)).clamp_min(1e-12 * cdiag.mean())
    l = (U * U).sum(1)
    z = q.sum() / h.sum()
    mu = (q + z * z * l) / (z * (h + z * l))
    return mu.clamp(1.0 / clamp, clamp), z.item(), q, h, l


def refresh(Y, Om, Dw, raw, k, select="kl", cdiag=None):
    """Polon's refresh from the sketch Y = X Om (d x ℓ, coordinates whitened by Dw) to (U, K) in the coordinates
    whitened by raw. Mirrors _refresh_fit (optim.py:8328-8458; Nyström with shift nu, Cholesky-QR basis, re-basing
    sc = (Dw / raw)^1/2, Rayleigh-Ritz with the diagonal-residual fill) and _refresh_write's selection (8462-8466).
    select: "kl" (production: largest λ - 1 - log λ) or "top" (largest λ).
    cdiag: the diagonal of the target whitened matrix in the new coordinates (default 1, i.e. raw is the curvature
    diagonal); with a learned diagonal D ≠ diag T it is diag(T) / D, and the residual fill is (cdiag - diag N)₊."""
    ell = Om.shape[1]
    eye = torch.eye(ell, dtype=Y.dtype, device=Y.device)
    nu = 1e-6 * Y.norm()
    for _ in range(6):
        Yn = Y + nu * Om
        C, info = torch.linalg.cholesky_ex(_sym(Om.T @ Yn))
        if int(info) == 0:
            break
        nu = nu * 10
    else:
        raise torch.linalg.LinAlgError("Nyström core not PD")
    F = torch.linalg.solve_triangular(C, Yn.T, upper=False).T
    FtF = _sym(F.T @ F)
    Lf, finfo = torch.linalg.cholesky_ex(FtF)
    if int(finfo) == 0:
        Uf = torch.linalg.solve_triangular(Lf, F.T, upper=False).T
        Mf = Lf.T @ Lf - nu * eye
    else:                                   # optim.py fallback: eigh form
        ev, Vf = torch.linalg.eigh(FtF)
        Sf = ev.clamp_min(0).sqrt()
        Uf = (F @ Vf) / Sf.clamp_min(Sf.max() * 1e-6 + 1e-30)
        Mf = torch.diag((ev - nu).clamp_min(0))
    floor = raw.max() * 1e-12 + 1e-30
    sc = (Dw / raw.clamp_min(floor)).sqrt()
    G = sc.unsqueeze(-1) * Uf
    Gg = _sym(G.T @ G)
    Lg, ginfo = torch.linalg.cholesky_ex(Gg + 1e-7 * Gg.diagonal().mean() * eye)
    if int(ginfo) != 0:
        raise torch.linalg.LinAlgError("re-based sketch Gram not PD")
    Rg = Lg.T
    Qg = torch.linalg.solve_triangular(Rg, G, upper=True, left=False)
    core = Rg @ Mf @ Rg.T
    res = ((1.0 if cdiag is None else cdiag) - ((Qg @ core) * Qg).sum(-1)).clamp_min(0)
    Kfull = core + Qg.T @ (res.unsqueeze(-1) * Qg)
    lam, V = torch.linalg.eigh(_sym(Kfull))
    lam = lam.clamp_min(1e-8)
    score = kl_score(lam) if select == "kl" else lam
    sel = torch.argsort(score, descending=True)[:k]
    return Qg @ V[:, sel], lam[sel]


def mm_refresh(Y, Om, Dw, raw, xd, mlt, mmA, mmB, k, gamma, has_state):
    """One refresh of LowRankCurvatureWhitenLoRA with lowrank_diag_mm (the reference for its math; one member).
    Y = X Om (coordinates whitened by Dw), Om = [U_prev | G], raw the Q / P EMA, xd = diag X (exact: tracked beside the
    sketch), mlt the learned multiplier (the whitening diagonal is raw ∘ mlt), mmA / mmB the averaged majorizer
    coefficients, has_state: a previous MM step wrote them. With q, h, l of `mm_diag_multiplier` at cdiag = xd:
      z = Σq / Σh,  a = q + z² l,  b = h + z l,  g = gamma if has_state else 0,
      mmA <- g mmA + (1 - g) a mlt²,  mmB <- g mmB + (1 - g) b mlt,  mlt_new = mmA / mmB   (the level z is absorbed),
      Dw_new = max(raw, floor) ∘ mlt_new,  (U, K) = refresh(..., Dw_new, select="top", cdiag=raw / Dw_new).
    Returns (U, K, Dw_new, mlt_new, mmA, mmB)."""
    _, _, q, h, l = mm_diag_multiplier(Y, Om, k, xd)
    z = q.sum() / h.sum()
    g = gamma if has_state else 0.0
    mmA = g * mmA + (1 - g) * (q + z * z * l) * mlt * mlt
    mmB = g * mmB + (1 - g) * (h + z * l) * mlt
    mlt_new = mmA / mmB
    Dw_new = raw.clamp_min(raw.max() * 1e-12 + 1e-30) * mlt_new
    U, K = refresh(Y, Om, Dw, Dw_new, k, select="top", cdiag=raw / Dw_new)
    return U, K, Dw_new, mlt_new, mmA, mmB


def refresh_fa(Y, Om, Dw, raw, k, floor=0.05):
    """Factor-analysis refresh: from the sketch Y = X Om (X in the coordinates whitened by the current Ψ = Dw), the
    Nyström Ritz pairs (λ, v) of X; the k largest with λ > 1 give the loadings Λ = Dw^1/2 V_k diag(λ_k - 1)^1/2 (the
    excess over the current diagonal, fa_diag_iter.py's update), and the new uniquenesses Ψ = max(raw - diag(Λ Λᵀ),
    floor raw). The model of T is Ψ + Λ Λᵀ (no diagonal fill: outside span(Λ) the metric is Ψ itself). One call is one
    FA iteration; successive refreshes alternate it with the sketch's subspace iteration. Returns (Ψ, Λ)."""
    ell = Om.shape[1]
    nu = 1e-6 * Y.norm()
    for _ in range(6):
        Yn = Y + nu * Om
        C, info = torch.linalg.cholesky_ex(_sym(Om.T @ Yn))
        if int(info) == 0:
            break
        nu = nu * 10
    else:
        raise torch.linalg.LinAlgError("Nyström core not PD")
    F = torch.linalg.solve_triangular(C, Yn.T, upper=False).T          # N + nu-shift = F Fᵀ
    ev, Vf = torch.linalg.eigh(_sym(F.T @ F))
    lam = ev - nu
    keep = torch.argsort(lam, descending=True)[:k]
    keep = keep[lam[keep] > 1]
    Uf = (F @ Vf[:, keep]) / ev[keep].clamp_min(1e-30).sqrt()
    Lam = Dw.sqrt().unsqueeze(-1) * Uf * (lam[keep] - 1).sqrt()
    if Lam.shape[1] < k:
        Lam = torch.cat([Lam, torch.zeros(Lam.shape[0], k - Lam.shape[1], dtype=Lam.dtype, device=Lam.device)], 1)
    Psi = torch.maximum(raw - (Lam ** 2).sum(1), floor * raw)
    return Psi, Lam


def fa_form(Psi, Lam, scale=1.0, shift=0.0):
    """The metric scale (Ψ + Λ Λᵀ) + shift I as D^1/2 (I + U (K - 1) Uᵀ) D^1/2, D = scale Ψ + shift: U, K from
    W = scale^1/2 D^-1/2 Λ = Q R, R Rᵀ = V E Vᵀ, U = Q V, K = 1 + E. Returns (D, U, K)."""
    D = scale * Psi + shift
    W = (scale ** 0.5) * Lam / D.sqrt().unsqueeze(-1)
    Q, R = torch.linalg.qr(W)
    e, V = torch.linalg.eigh(_sym(R @ R.T))
    return D, Q @ V, 1 + e.clamp_min(0)


def pick(lam, V, k, select="kl"):
    """k of the eigenpairs (lam, V) by KL score or largest eigenvalue."""
    lam = lam.clamp_min(lam.max() * 1e-12)
    score = kl_score(lam) if select == "kl" else lam
    sel = torch.argsort(score, descending=True)[:k]
    return V[:, sel].contiguous(), lam[sel]


def exact_pick(R, k, select="kl", eig_dtype=None):
    """k eigenpairs of a dense whitened matrix R by KL score or largest eigenvalue (no fill: R's own values).
    eig_dtype: run the eigendecomposition in this dtype (fp32 for d = 8192 on a GPU), results in R's dtype."""
    lam, V = torch.linalg.eigh(_sym(R if eig_dtype is None else R.to(eig_dtype)))
    U, K = pick(lam, V, k, select)
    return U.to(R.dtype), K.to(R.dtype)


def gap_weighted(theta2, lam, k):
    """Σ_mi θ_mi² (λ_i - λ_m)² / k for squared tangents (or their variances) theta2 ((d-k) x k): the first-order value
    of `commutator` for U = V_k + V_⊥ Θ (mixing two near-equal eigenvalues costs nothing)."""
    return (theta2 * (lam[:k][None, :] - lam[k:][:, None]) ** 2).sum().item() / k


def commutator(U, R):
    """‖[U Uᵀ, R]‖_F² / (2k) = (‖R U‖_F² - ‖Uᵀ R U‖_F²) / k: how far span(U) is from an invariant subspace of R
    (0 for any k eigenvectors, whatever the selection rule)."""
    RU = R @ U
    return ((RU ** 2).sum() - ((U.T @ RU) ** 2).sum()).item() / U.shape[1]


def subspace_overlap(U, V):
    """‖Uᵀ V‖_F² / k for orthonormal U, V (d x k): mean cos² of the principal angles (1 = same subspace)."""
    return ((U.T @ V) ** 2).sum().item() / V.shape[1]


class WarmSketchSim:
    """Polon's per-side d-side estimator under a fixed population: Gaussian rows g ~ N(0, T), m per sketch update.

    Th: T^1/2 (d x d, raw coordinates). Per update: Z = g / √m (so E ZᵀZ = T), raw <- b raw + (1 - b) diag(ZᵀZ),
    Ny <- b Ny + (1 - b) Zwᵀ (Zw Om) (optim.py:8114 resid8 / 8106 dense), and (track_full) the dense full EMA
    S <- b S + (1 - b) ZᵀZ for the exact comparators. At a refresh: (U, K) = refresh(Ny, Om, Dw, raw), Dw <- raw,
    fresh G, re-seed (optim.py:8459-8500). Start: raw = S = diag(T), T (burned in), U random, K = 1."""

    def __init__(self, Th, k, p, m, b, n_upd, gen, select="kl", probe="rademacher", track_full=True, U0=None,
                 fa=False, fa_floor=0.05, dmm=False):
        self.Th, self.k, self.p, self.m, self.b, self.n_upd = Th, k, p, m, b, n_upd
        self.fa, self.fa_floor, self.dmm = fa, fa_floor, dmm
        self.mlt = torch.ones(Th.shape[0], dtype=Th.dtype, device=Th.device)   # dmm: learned D = raw ∘ mlt
        self.mm_log = []
        self.gen, self.select, self.probe, self.track_full = gen, select, probe, track_full
        d = Th.shape[0]
        self.d, dt, dev = d, Th.dtype, Th.device
        T = Th @ Th
        self.raw = T.diagonal().clone()
        self.Dw = self.raw.clone()
        self.S = T.clone() if track_full else None
        if U0 is None:
            U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev, dtype=dt)).Q
        self.U, self.K = U0, torch.ones(k, dtype=dt, device=dev)
        self.Psi, self.Lam = self.raw.clone(), torch.zeros(d, k, dtype=dt, device=dev)   # fa: model Ψ + Λ Λᵀ
        self.G = probe_columns(d, p, gen, probe, dt, dev)
        self.Om, self.Ny = reseed(self.U, self.K, self.G)
        self.refreshes = 0

    def window(self):
        b = self.b
        for _ in range(self.n_upd):
            Z = torch.randn(self.m, self.d, generator=self.gen, device=self.Th.device, dtype=self.Th.dtype) @ self.Th
            Z = Z / math.sqrt(self.m)
            self.raw.mul_(b).add_((Z * Z).sum(0), alpha=1 - b)
            Zw = Z / self.Dw.sqrt()
            self.Ny.mul_(b).add_(Zw.T @ (Zw @ self.Om), alpha=1 - b)
            if self.track_full:
                self.S.mul_(b).add_(Z.T @ Z, alpha=1 - b)

    def refresh(self):
        if self.fa:     # whitening by Ψ, not raw: Dw <- Ψ, and the re-seed carries R̂ = Ψ^-1/2 (Ψ + Λ Λᵀ) Ψ^-1/2
            Psi, Lam = refresh_fa(self.Ny.double(), self.Om.double(), self.Dw.double(), self.raw.double(), self.k,
                                  self.fa_floor)
            _, U, K = fa_form(Psi, Lam)
            self.Psi, self.Lam = Psi.to(self.Th.dtype), Lam.to(self.Th.dtype)
            self.U, self.K = U.to(self.Th.dtype), K.to(self.Th.dtype)
            self.Dw = self.Psi.clone()
        elif self.dmm:  # one MM diagonal step scored on the frozen U_prev with the fresh G, then polon's refresh at it
            Y, Om, Dw, raw = self.Ny.double(), self.Om.double(), self.Dw.double(), self.raw.double()
            mu, z, _, _, _ = mm_diag_multiplier(Y, Om, self.k, raw / Dw)
            mlt = self.mlt.double() * mu
            mlt = mlt / mlt.log().mean().exp()
            Dnew = raw * mlt
            U, K = refresh(Y, Om, Dw, Dnew, self.k, self.select, cdiag=raw / Dnew)
            self.U, self.K = U.to(self.Th.dtype), K.to(self.Th.dtype)
            self.mlt = mlt.to(self.Th.dtype)
            self.Dw = Dnew.to(self.Th.dtype)
            lm = mu.log()
            self.mm_log.append(dict(z=z, step_std=(lm - lm.mean()).std().item(), clamped=(mu.log().abs() >= math.log(8.0) - 1e-9).double().mean().item()))
        else:
            U, K = refresh(self.Ny.double(), self.Om.double(), self.Dw.double(), self.raw.double(), self.k, self.select)
            self.U, self.K = U.to(self.Th.dtype), K.to(self.Th.dtype)
            self.Dw = self.raw.clone()
        self.G = probe_columns(self.d, self.p, self.gen, self.probe, self.Th.dtype, self.Th.device)
        self.Om, self.Ny = reseed(self.U, self.K, self.G)
        self.refreshes += 1

    def step(self):
        self.window()
        self.refresh()

    def whitened_full(self):
        """The full EMA estimate in the current raw coordinates: raw^-1/2 S raw^-1/2."""
        s = self.raw.rsqrt()
        return self.S * s[:, None] * s[None, :]


def contraction(lam, k, a, K=None):
    """c (d-k x k): per-refresh contraction of the (m, i) tangent component, lam descending (population λ of R)."""
    li, lm = lam[:k], lam[k:]
    Ki = li if K is None else K
    mu = a * Ki + (1 - a) * li
    return (a * Ki[None, :] + (1 - a) * lm[:, None]) / mu[None, :], mu


def stationary_var(lam, k, a, n_w, K=None):
    """Linearized stationary Var θ_mi of the warm sketch (d-k x k) and of exact top-k of the full EMA
    (n_full = n_w (1 + a) / (1 - a)); see the module docstring."""
    c, mu = contraction(lam, k, a, K)
    li, lm = lam[:k], lam[k:]
    warm = (1 - a) ** 2 * lm[:, None] * li[None, :] / (n_w * mu[None, :] ** 2 * (1 - c ** 2))
    n_full = n_w * (1 + a) / (1 - a)
    exact = lm[:, None] * li[None, :] / (n_full * (li[None, :] - lm[:, None]).clamp_min(1e-12) ** 2)
    return warm, exact, c


def ema_neff(b, n_upd):
    """(n_w, n_full) per unit row-rate: the effective number of updates of the window part of an EMA with per-update
    decay b over n_upd updates ((Σw)² / Σw²), and of the infinite EMA ((1 + b) / (1 - b))."""
    a = b ** n_upd
    full = (1 + b) / (1 - b)
    return full * (1 - a) / (1 + a), full


def sample_subspace(V, k, var, gen, cap=1.0):
    """U = orth(V_k + V_⊥ Θ), Θ_mi ~ N(0, min(var_mi, cap)): a draw from the linearized stationary law."""
    Th = torch.randn(var.shape, generator=gen, device=V.device, dtype=V.dtype) * var.clamp_max(cap).sqrt()
    return torch.linalg.qr(V[:, :k] + V[:, k:] @ Th).Q


def neff_frobenius(S, T1, T2, Tm):
    """Effective sample size of an estimate S of the population (merged truth Tm, scaled): Wishart matching
    E‖S - T‖_F² = (tr(T)² + ‖T‖_F²) / n, with T = s Tm, s = tr S / tr Tm and the truth's own noise
    ‖T1 - T2‖_F² / 4 (s²) removed (T1, T2 the two disjoint halves of Tm). Returns (n_eff, s, noise share of truth)."""
    s = (S.diagonal().sum() / Tm.diagonal().sum()).item()
    T = s * Tm
    tot = ((S - T) ** 2).sum().item()
    tn = s * s * ((T1 - T2) ** 2).sum().item() / 4
    num = T.diagonal().sum().item() ** 2 + (T ** 2).sum().item()
    return num / max(tot - tn, 1e-30 * num), s, tn / tot
