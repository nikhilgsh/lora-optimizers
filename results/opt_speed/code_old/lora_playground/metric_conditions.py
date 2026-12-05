"""Optimality conditions of the diagonal + rank-k d-side metric, and their unbiased estimators from row blocks.

Family and objective. T (d x d) the target metric, X = D^-1/2 Y D^-1/2 its modeled inverse, Y = w0 I + U W Uᵀ (D a
positive diagonal, U d x k with UᵀU = I in the D-whitened coordinates, W symmetric k x k). With A = D^-1/2 T D^-1/2:
    L(X) = ‖I - T^1/2 X T^1/2‖_F² = d - 2 tr(Y A) + tr(Y A Y A),        J = 1 - tr(Y A) / sqrt(d tr(Y A Y A)),
    min_s L(s X) = d (1 - (1 - J)²)  at  s = tr(Y A) / tr(Y A Y A):  on a family closed under X -> s X (w0 and W
    free: any D, damped or not) minimizing L and minimizing J select the same metric up to its scale, and the scale L
    picks satisfies tr(Y A) = tr(Y A Y A).
    dL = -2 <δX, T - T X T> = -2 tr(δY E),   E = A - A Y A.
Conditions (dL = 0 on each block):
    level     δY = I:                       tr E = 0            (atom I, W held fixed; with the weights condition it
                                                                 is equivalent to tr (I - UUᵀ) E = 0, the atom P)
    weights   δY = U δW Uᵀ:                 Uᵀ E U = 0          (full core)   or   diag(Uᵀ E U) = 0   (W diagonal)
    diagonal  δX = -1/2 (Δ X + X Δ), Δ = δ log D:   dL = 2 Σ_j Δ_j (a_j - b_j),   a = diag(Y A), b = diag(Y A Y A)
              condition a = b; descent direction of log D_j is sign(b_j - a_j): D_j <- D_j (b_j / a_j)^α, α > 0
    basis     δU = (I - UUᵀ) B:             dL = -4 tr(Bᵀ (I - UUᵀ) E U W):     (I - UUᵀ) E U W = 0
Special case of the diagonal step: U exact eigenvectors of A (A U = U Λ), Y = (1/z) P + U Λ⁻¹ Uᵀ. Then with H = P A P,
h = diag H, q = diag H², l_j = Σ_i U_ji²:  a = h / z + l,  b = q / z² + l,  b / a = (q + z² l) / (z (h + z l)): the MM
multiplier of lowrank_diag_mm (lora_playground.warm_sketch.mm_diag_multiplier), i.e. α = 1 with in-sample statistics.

Estimators. The target is A = s0 C* + diag(e): C* = E[Z_uᵀ Z_u] for the whitened rows Z_u (r x d) of one update (the
independent unit is the update; rows of one update may be dependent), s0 the total weight of the running average the
metric should represent, e = δ' / D the damping (known). From updates u = 1..m with weights ω_u, Σ ω_u = 1,
C_u = Z_uᵀ Z_u, Ĉ = Σ ω_u C_u, c2 = 1 - Σ ω_u²:
    Â            = s0 Ĉ + diag(e)                                             (unbiased for A)
    (A Y A)^     = s0² [Ĉ Y Ĉ - Σ ω_u² C_u Y C_u] / c2 + s0 (Ĉ Y e + e Y Ĉ) + e Y e   (unbiased for A Y A for a Y
                   that does not depend on these updates: [·] / c2 = Σ_{u≠v} ω_u ω_v C_u Y C_v / Σ_{u≠v} ω_u ω_v)
    Ê = Â - (A Y A)^, and every residual above is a linear functional of Ê: unbiased, variance O(1 / m). The self
    terms need only the blocks P_u = Z_u U (r x k), G_u = Z_u Z_uᵀ, M_u = Z_u Y Z_uᵀ = w0 G_u + P_u W P_uᵀ (r x r):
        tr(C_u Y C_u) = <M_u, G_u>,  Uᵀ C_u Y C_u U = P_uᵀ M_u P_u,  C_u Y C_u U = Z_uᵀ M_u P_u,
        diag(Y C_u Y C_u) = rowsum[(Y Z_uᵀ M_u) ∘ Z_uᵀ],   Y Z_uᵀ = w0 Z_uᵀ + U W P_uᵀ.
    A Y solved from the same updates makes its own residual zero by construction and is biased at O(1 / m).
`WindowStats` holds Z (m, r, d), ω, s0, e and forms these; `exact_terms` is the same with A itself.
"""
import torch


def sym(M):
    return 0.5 * (M + M.mT)


def y_dense(w0, U, W):
    Y = U @ (W if W.dim() == 2 else torch.diag(W)) @ U.T
    Y.diagonal().add_(w0)
    return Y


def _wm(W):
    return W if W.dim() == 2 else torch.diag(W)


def exact_terms(A, w0, U, W):
    """A, A Y A and the residual pieces for the exact target A (d x d)."""
    Y = y_dense(w0, U, W)
    return _pieces(A, A @ Y @ A, Y, w0, U, _wm(W))


def _pieces(Ah, AYA, Y, w0, U, W):
    E = Ah - AYA
    EU = E @ U
    f, q = (Y * Ah).sum(), (Y * AYA).sum()
    d = Ah.shape[0]
    return dict(level=E.diagonal().sum(), weights=sym(U.T @ EU), a=(Y * Ah).sum(1), b=(Y * AYA).sum(1),
                basis=(EU - U @ (U.T @ EU)) @ W, f=f, q=q, L=d - 2.0 * f + q, J=1.0 - f / (d * q).sqrt())


class WindowStats:
    """Unbiased Â and (A Y A)^ from the row blocks of m updates (see the module docstring)."""

    def __init__(self, Z, om=None, s0=1.0, e=None):
        self.Z = Z
        m, r, d = Z.shape
        om = torch.full((m,), 1.0 / m, dtype=Z.dtype, device=Z.device) if om is None else om / om.sum()
        self.om, self.s0 = om, s0
        self.e = torch.zeros(d, dtype=Z.dtype, device=Z.device) if e is None else e
        self.c2 = 1.0 - om.square().sum()
        self.C = torch.zeros(d, d, dtype=Z.dtype, device=Z.device)        # Ĉ (one update at a time: d² transients)
        for u in range(m):
            self.C.addmm_(Z[u].T, Z[u], alpha=float(om[u]))
        self.G = Z @ Z.mT                                                 # G_u (m, r, r)

    def a_hat(self):
        Ah = self.s0 * self.C
        Ah = Ah.clone()
        Ah.diagonal().add_(self.e)
        return Ah

    def aya_hat(self, w0, U, W):
        """(A Y A)^ as a dense d x d matrix."""
        W = _wm(W)
        Y = y_dense(w0, U, W)
        P = self.Z @ U                                                    # (m, r, k)
        M = w0 * self.G + P @ W @ P.mT                                    # M_u
        selfm = torch.zeros_like(self.C)
        for u in range(self.Z.shape[0]):
            selfm.addmm_(self.Z[u].T, M[u] @ self.Z[u], alpha=float(self.om[u]) ** 2)
        cyc = (self.C @ Y @ self.C - selfm) / self.c2
        ye = Y * self.e.unsqueeze(0)
        cross = self.C @ ye
        return self.s0 ** 2 * cyc + self.s0 * (cross + cross.T) + self.e.unsqueeze(1) * ye

    def terms(self, w0, U, W):
        Y = y_dense(w0, U, _wm(W))
        return _pieces(self.a_hat(), self.aya_hat(w0, U, W), Y, w0, U, _wm(W))

    def frame(self, U):
        """Sufficient statistics of every Y diagonal in the frame of U: t1 = tr A, t2 = tr A², s = diag(UᵀAU),
        zeta = diag(UᵀA²U), H = (UᵀAU) ∘ (UᵀAU) -- all for the target A, quadratic ones from different updates."""
        s0, e, om = self.s0, self.e, self.om
        k = U.shape[1]
        zero = torch.zeros(k, k, dtype=U.dtype, device=U.device)
        A2 = self.aya_hat(1.0, U, zero)
        P = self.Z @ U
        Su = P.mT @ P                                                     # UᵀC_uU (m, k, k)
        Sh = torch.einsum("u,uij->ij", om, Su)
        SS = (Sh * Sh - torch.einsum("u,uij->ij", om.square(), Su * Su)) / self.c2
        Se = U.T @ (e.unsqueeze(1) * U)
        Ah = self.a_hat()
        return dict(t1=Ah.diagonal().sum(), t2=A2.diagonal().sum(), s=(U * (Ah @ U)).sum(0),
                    zeta=(U * (A2 @ U)).sum(0), H=s0 * s0 * SS + 2.0 * s0 * Sh * Se + Se * Se)


def window_gram(Z, om):
    """Ĉ = Σ ω_u Z_uᵀ Z_u (d x d) for the weights ω normalized to sum 1 (one update at a time, as `WindowStats`)."""
    om = om / om.sum()
    C = torch.zeros(Z.shape[2], Z.shape[2], dtype=Z.dtype, device=Z.device)
    for u in range(Z.shape[0]):
        C.addmm_(Z[u].T, Z[u], alpha=float(om[u]))
    return C


def frame_scaled(Z, om, s0, e, U, C, v):
    """`WindowStats(Z * v, om, s0, e).frame(U)` without a d x d x d product: Z (m, r, d) the rows before the
    elementwise rescale v (d,), C = `window_gram(Z, om)` (reused across v), e the damping in the rescaled
    coordinates. With Z' = Z v, Ĉ' = v Ĉ v, P_u = Z'_u U, G_u = Z'_u Z'_uᵀ, S_u = P_uᵀ P_u:
        t1 = s0 Σ_j v_j² Ĉ_jj + Σ e,
        t2 = s0² (v²ᵀ (Ĉ ∘ Ĉ) v² - Σ ω_u² ‖G_u‖²) / c2 + 2 s0 Σ_j Ĉ'_jj e_j + Σ e²,
        s = s0 diag(Uᵀ Ĉ' U) + diag(Uᵀ E U),
        zeta = s0² (‖Ĉ' u_i‖² - Σ ω_u² (P_uᵀ G_u P_u)_ii) / c2 + 2 s0 (Uᵀ Ĉ' E U)_ii + (Uᵀ E² U)_ii,
        H = s0² (S ∘ S - Σ ω_u² S_u ∘ S_u) / c2 + 2 s0 S ∘ (UᵀEU) + (UᵀEU) ∘ (UᵀEU),   S = Uᵀ Ĉ' U
    (the same unbiased forms as `WindowStats.frame`: products of different updates only). Cost m r d k + d² k."""
    om = om / om.sum()
    c2 = 1.0 - om.square().sum()
    v2 = v * v
    Zs = Z * v
    P = Zs @ U                                                        # (m, r, k)
    G = Zs @ Zs.mT                                                    # (m, r, r)
    om2 = om.square()
    CU = v.unsqueeze(1) * (C @ (v.unsqueeze(1) * U))                  # Ĉ' U
    Sh = U.T @ CU
    Su = P.mT @ P                                                     # (m, k, k)
    cd = C.diagonal() * v2                                            # diag Ĉ'
    g2 = (om2 * G.square().sum((1, 2))).sum()
    zs = torch.einsum("u,uk->k", om2, ((G @ P) * P).sum(1))
    Se = U.T @ (e.unsqueeze(1) * U)
    SS = (Sh * Sh - torch.einsum("u,uij->ij", om2, Su * Su)) / c2
    eU = e.unsqueeze(1) * U
    return dict(t1=s0 * cd.sum() + e.sum(),
                t2=s0 * s0 * (((C * C) @ v2) @ v2 - g2) / c2 + 2.0 * s0 * (cd * e).sum() + e.square().sum(),
                s=s0 * Sh.diagonal() + (U * eU).sum(0),
                zeta=s0 * s0 * (CU.square().sum(0) - zs) / c2 + 2.0 * s0 * (CU * eU).sum(0) + eU.square().sum(0),
                H=s0 * s0 * SS + 2.0 * s0 * Sh * Se + Se * Se)


def frame_j(fr, w0, w, d):
    """Ĵ = 1 - f / sqrt(d q) of Y = w0 I + U diag(w) Uᵀ from a frame (`WindowStats.frame`, `frame_scaled`,
    `exact_frame`): f = tr(Y A) = w0 t1 + w·s, q = tr(Y A Y A) = w0² t2 + 2 w0 w·zeta + wᵀ H w."""
    f = w0 * fr["t1"] + w @ fr["s"]
    q = w0 * w0 * fr["t2"] + 2.0 * w0 * (w @ fr["zeta"]) + w @ fr["H"] @ w
    return 1.0 - f / (d * q).sqrt()


def exact_frame(A, U):
    S = U.T @ A @ U
    return dict(t1=A.diagonal().sum(), t2=(A * A).sum(), s=S.diagonal(), zeta=(U * (A @ (A @ U))).sum(0), H=S * S)


def solve_atoms(fr, atoms):
    """Least-squares coefficients c of Y = Σ_i c_i (α_i I + U diag(β_i) Uᵀ): Ψ c = φ, φ_i = tr(B_i A),
    Ψ_ij = tr(B_i A B_j A). Returns (w0, w): Y = w0 I + U diag(w) Uᵀ."""
    n = len(atoms)
    dt, dev = fr["H"].dtype, fr["H"].device
    phi = torch.zeros(n, dtype=dt, device=dev)
    Psi = torch.zeros(n, n, dtype=dt, device=dev)
    for i, (ai, bi) in enumerate(atoms):
        phi[i] = ai * fr["t1"] + bi @ fr["s"]
        for j, (aj, bj) in enumerate(atoms):
            Psi[i, j] = ai * aj * fr["t2"] + ai * (bj @ fr["zeta"]) + aj * (bi @ fr["zeta"]) + bi @ fr["H"] @ bj
    c = torch.linalg.lstsq(sym(Psi), phi.unsqueeze(1)).solution.squeeze(1)
    return sum(ci * ai for ci, (ai, _) in zip(c, atoms)), sum(ci * bi for ci, (_, bi) in zip(c, atoms))


def solve_weights(fr):
    """Level + per-direction weights, the (k + 1) x (k + 1) system: [[t2, ζᵀ], [ζ, H]] (w0, w) = (t1, s)."""
    k = fr["s"].numel()
    Psi = torch.zeros(k + 1, k + 1, dtype=fr["H"].dtype, device=fr["H"].device)
    Psi[0, 0], Psi[0, 1:], Psi[1:, 0], Psi[1:, 1:] = fr["t2"], fr["zeta"], fr["zeta"], fr["H"]
    c = torch.linalg.lstsq(sym(Psi), torch.cat([fr["t1"].view(1), fr["s"]]).unsqueeze(1)).solution.squeeze(1)
    return c[0], c[1:]


def nested_families(K):
    """The nested sub-families of level + per-direction weights built on a given spectrum K (k,) of the basis:
    level {I - UUᵀ, U K⁻¹ Uᵀ}  ⊂  shrink {I, UUᵀ, U K⁻¹ Uᵀ}  ⊂  weights {I, u_i u_iᵀ}."""
    one = torch.ones_like(K)
    return {"level": [(1.0, -one), (0.0, 1.0 / K)], "shrink": [(1.0, 0.0 * one), (0.0, one), (0.0, 1.0 / K)]}


def diag_step(a, b, alpha):
    """Multiplier of D: (b / a)^α (entries where either side is not positive are left at 1)."""
    ok = (a > 0) & (b > 0)
    return torch.where(ok, (b / a.clamp_min(1e-300)).clamp_min(1e-300).pow(alpha), torch.ones_like(a))
