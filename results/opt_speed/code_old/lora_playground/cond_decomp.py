"""One-step quadratic decomposition of factor-step directions built from one LoRA momentum.

Per LoRA factor X (A: r x d_in, B: d_out x r) with momentum M, the DiMuon direction
(third_party/dimuon.py `_conditioner` and `Dimuon.step`) is

    D = L ⊙ polar(L ⊙ M ⊙ R) ⊙ R,    L_i = (e^row_i / max e^row + δ)^(-1/4),  R_j = (e^col_j / max e^col + δ)^(-1/4)

(e^row_i = ||M[i, :]||², e^col_j = ||M[:, j]||², δ = 1e-4; L acts on rows, R on columns). Variants keep one or both
conditioners: `muon` none, `L_only` L, `R_only` R, `dimuon` both, and the side-resolved `d_only` / `r_only` (the
conditioner on the d-side coordinates only: R for A, L for B; resp. the r-side only). Every direction is returned with
unit Frobenius norm, as DiMuon's step is Frobenius-normalised per factor before its scale.

For a pair with scaling s = alpha/r, factor directions (D_A, D_B) and the factor path A - t D_A, B - t D_B, the merged
weight moves by W(t) - W0 = -t Δ + t² s D_B D_A with Δ = s (B D_A + D_B A), so with ḡ = ∇_W L:

    L(t) ≈ L0 - t g1 + t² (b + h/2),   g1 = <ḡ, Δ> = <∇_A L, D_A> + <∇_B L, D_B>,   b = s <ḡ, D_B D_A>,   h = Δᵀ G Δ

(G the Gauss-Newton matrix). Predicted best decrease g1²/(2h) (GN only) or g1²/(2 (h + 2b)) (with the factor-path
bilinear term).
"""
from __future__ import annotations

import torch

from .third_party.dimuon import _conditioner, _polar_express

DIRECTIONS = ("muon", "L_only", "R_only", "d_only", "r_only", "dimuon")


def _uses(kind: str, side: str) -> tuple[bool, bool]:
    """(use L, use R) for direction `kind` on factor `side` ('A': rows = r side; 'B': rows = d_out side)."""
    if kind == "muon":
        return False, False
    if kind == "L_only":
        return True, False
    if kind == "R_only":
        return False, True
    if kind == "dimuon":
        return True, True
    if kind == "d_only":
        return (False, True) if side == "A" else (True, False)
    if kind == "r_only":
        return (True, False) if side == "A" else (False, True)
    raise ValueError(kind)


def factor_direction(M: torch.Tensor, kind: str, side: str, precision: str = "fp32",
                     damping: float = 1e-4, M_inner: torch.Tensor | None = None) -> torch.Tensor:
    """Unit-Frobenius direction (fp32) from one factor's momentum M (2-D). Conditioners from M (the OLD momentum);
    the polar is taken of the conditioned M_inner (default M itself; DiMuon's step uses the new momentum
    beta M + (1 - beta) g there)."""
    M3 = M.float().unsqueeze(0)
    X3 = M3 if M_inner is None else M_inner.float().unsqueeze(0)
    useL, useR = _uses(kind, side)
    L = _conditioner(M3, -1, damping) if useL else torch.ones(M3.shape[:2], device=M.device)
    R = _conditioner(M3, -2, damping) if useR else torch.ones(1, M3.shape[2], device=M.device)
    inner = L[..., :, None] * X3 * R[..., None, :]
    D = (L[..., :, None] * _polar_express(inner, precision) * R[..., None, :])[0]
    return D / D.norm()


def outlier_index(M: torch.Tensor, side: str, frac: float = 0.01) -> torch.Tensor:
    """Indices of the top `frac` d-side coordinates by momentum energy (scripts/analysis/momentum_column_outliers.py):
    A (r x d_in): columns, e_j = ||M[:, j]||²; B (d_out x r): rows, e_i = ||M[i, :]||²."""
    e = (M.float() ** 2).sum(0 if side == "A" else 1)
    return torch.argsort(e, descending=True)[: max(1, int(e.numel() * frac))]


def split_outlier(D: torch.Tensor, idx: torch.Tensor, side: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(D restricted to the outlier d-side coordinates, D restricted to the rest); they sum to D."""
    mask = torch.zeros(D.shape[1] if side == "A" else D.shape[0], dtype=torch.bool, device=D.device)
    mask[idx] = True
    m = mask[None, :] if side == "A" else mask[:, None]
    return D * m, D * ~m


def merged_inner(A, B, s, dA1, dB1, dA2, dB2) -> float:
    """<Δ1, Δ2>_F for Δk = s (B dAk + dBk A), from r x r Grams (float64)."""
    A, B, dA1, dB1, dA2, dB2 = (t.double() for t in (A, B, dA1, dB1, dA2, dB2))
    GB, GA = B.T @ B, A @ A.T
    v = ((GB @ dA1) * dA2).sum() + ((dB1 @ GA) * dB2).sum() \
        + ((B.T @ dB2) * (dA1 @ A.T)).sum() + ((B.T @ dB1) * (dA2 @ A.T)).sum()
    return (s * s * v).item()


def first_order(gA, gB, dA, dB) -> float:
    """g1 = <∇_A L, dA> + <∇_B L, dB> (= <ḡ_W, s (B dA + dB A)>)."""
    return ((gA.double() * dA.double()).sum() + (gB.double() * dB.double()).sum()).item()


def bilinear(gW, s, dA, dB) -> float:
    """b = s <ḡ_W, dB dA>."""
    return (s * ((dB.double().T @ gW.double()) * dA.double()).sum()).item()


def gn_terms(lg: torch.Tensor, dz1: torch.Tensor, dz2: torch.Tensor | None = None):
    """Token sums of the softmax-CE Gauss-Newton form: dz1ᵀ(diag p - p pᵀ)dz1 and, with dz2, also dz2ᵀ(..)dz2 and
    dz1ᵀ(..)dz2. lg, dz: (n, V). Returns float64 scalars (tensors)."""
    p = torch.softmax(lg.float(), -1)
    c1 = dz1.float() - (p * dz1.float()).sum(-1, keepdim=True)
    h11 = (p * c1 * c1).sum(-1).double().sum()
    if dz2 is None:
        return h11
    c2 = dz2.float() - (p * dz2.float()).sum(-1, keepdim=True)
    return h11, (p * c2 * c2).sum(-1).double().sum(), (p * c1 * c2).sum(-1).double().sum()


def sym_pow(evals: torch.Tensor, evecs: torch.Tensor, p: float) -> torch.Tensor:
    """V diag(λ^p) Vᵀ for an SPD matrix given by its eigh (λ > 0)."""
    return (evecs * evals.pow(p)) @ evecs.T


def kfac_tilde(S: torch.Tensor, damping: float = 1e-4) -> torch.Tensor:
    """S / (tr S / d) + damping I (dense) — the mean-eigenvalue-normalised, damped second moment."""
    d = S.shape[0]
    St = S / (S.diagonal().sum() / d)
    return St + damping * torch.eye(d, device=S.device, dtype=S.dtype)


def side_direction(M: torch.Tensor, side: str, Pa, Pb, precision: str = "fp32") -> torch.Tensor:
    """d-side-only conditioned direction, unit Frobenius. A (r x d_in): polar(M Pa) Pb; B (d_out x r): Pb polar(Pa M).
    Pa, Pb: a vector (diagonal operator) or a dense symmetric matrix on the d side; the r side is unconditioned."""
    M = M.float()
    if side == "A":
        X = M * Pa if Pa.dim() == 1 else M @ Pa
        Pz = _polar_express(X.unsqueeze(0), precision)[0]
        D = Pz * Pb if Pb.dim() == 1 else Pz @ Pb
    else:
        X = Pa[:, None] * M if Pa.dim() == 1 else Pa @ M
        Pz = _polar_express(X.unsqueeze(0), precision)[0]
        D = Pb[:, None] * Pz if Pb.dim() == 1 else Pb @ Pz
    return D / D.norm().clamp_min(1e-30)      # all-zero only when an SNR weight vector f is all zero


RSIDE = ("r_dimuon", "r_colnorm", "r_diagK", "r_gram")   # r_scalar is supported but is a no-op after renormalising


def _damped_pow(X: torch.Tensor, p: float, damping: float = 1e-4) -> torch.Tensor:
    """(X + damping * max X)^p for a nonnegative vector, or (X + damping * λ_max I)^p for a PSD matrix (eigh)."""
    if X.dim() == 1:
        return (X + damping * X.max().clamp_min(1e-30)).pow(p)
    lam, V = torch.linalg.eigh(0.5 * (X + X.T).double())
    lam = lam.clamp_min(0) + damping * lam.max().clamp_min(1e-30)
    return ((V * lam.pow(p)) @ V.T).float()


def r_side_ops(kind: str, A, B, MA, MB, damping: float = 1e-4):
    """r-side operators (vector, dense r x r, or 0-d scalar) for factor A (acts on A's rows) and factor B (B's columns),
    relative damping X + damping * max X."""
    A, B, MA, MB = A.float(), B.float(), MA.float(), MB.float()
    if kind == "r_dimuon":
        return (_conditioner(MA.unsqueeze(0), -1, damping)[0], _conditioner(MB.unsqueeze(0), -2, damping)[0])
    if kind == "r_scalar":
        r = A.shape[0]
        return ((B.pow(2).sum() / r).pow(-0.25), (A.pow(2).sum() / r).pow(-0.25))
    if kind == "r_colnorm":
        return _damped_pow(B.pow(2).sum(0), -0.25, damping), _damped_pow(A.pow(2).sum(1), -0.25, damping)
    if kind == "r_diagK":
        s_out = MB.pow(2).sum(1)
        s_out = s_out / s_out.max().clamp_min(1e-30)
        s_in = MA.pow(2).sum(0)
        s_in = s_in / s_in.max().clamp_min(1e-30)
        return (_damped_pow((B.pow(2) * s_out[:, None]).sum(0), -0.25, damping),
                _damped_pow((A.pow(2) * s_in[None, :]).sum(1), -0.25, damping))
    if kind == "r_gram":
        return _damped_pow(B.T @ B, -0.25, damping), _damped_pow(A @ A.T, -0.25, damping)
    raise ValueError(kind)


def r_side_direction(M, side: str, Pr, Md=None, precision: str = "fp32", damping: float = 1e-4, M_inner=None):
    """DiMuon d-side conditioner (from the stored momentum Md, default M) with r-side operator Pr inside and outside
    the polar: A: Pr polar(Pr X R) R, B: L polar(L X Pr) Pr, X = M_inner (default M); unit Frobenius per factor, as
    DiMuon's step, so only Pr's shape matters."""
    Md = (M if Md is None else Md).float().unsqueeze(0)
    X = (M if M_inner is None else M_inner).float()

    def ap(P, Y, left):
        if P.dim() == 0:
            return P * Y
        if P.dim() == 1:
            return P[:, None] * Y if left else Y * P[None, :]
        return P @ Y if left else Y @ P
    if side == "A":
        R = _conditioner(Md, -2, damping)[0]
        base = _polar_express(ap(Pr, X, True).mul(R[None, :]).unsqueeze(0), precision)[0] * R[None, :]
        D = ap(Pr, base, True)
        return D / D.norm()
    L = _conditioner(Md, -1, damping)[0]
    base = L[:, None] * _polar_express(ap(Pr, L[:, None] * X, False).unsqueeze(0), precision)[0]
    D = ap(Pr, base, False)
    return D / D.norm()


def snr_per_coord(Gs: torch.Tensor, side: str, V: torch.Tensor | None = None) -> torch.Tensor:
    """Bias-corrected per-draw signal-to-noise of each d-side coordinate from K gradient draws Gs.
    A: Gs (K, r, d), coordinates = columns of Gs V; B: Gs (K, d, r), coordinates = rows of Vᵀ Gs (V = identity if None).
    m = mean over draws (an r-vector per coordinate), v = unbiased per-draw variance Σ_k ||g_k - m||² / (K - 1),
    s = max(||m||² - v / K, 0) / v."""
    Gs = Gs.float()
    if V is not None:
        Gs = Gs @ V if side == "A" else V.T @ Gs
    K = Gs.shape[0]
    m = Gs.mean(0)
    ax = 0 if side == "A" else 1           # the r axis of m
    m2 = m.pow(2).sum(ax)
    v = (Gs - m).pow(2).sum(0).sum(ax) / (K - 1)
    return (m2 - v / K).clamp_min(0) / v.clamp_min(1e-30)


def kl_fit(Gs: torch.Tensor, diag: bool, iters: int = 8, delta: float = 1e-4):
    """Matrix-normal / KL (Q ⊗ P) fixed point to weight-gradient samples Gs (N, d_out, d_in), flip-flop with damped
    inverses (X / λ_max + δ I, or x / max x + δ for a diagonal):
        P = Σ_s G_s Q̃⁻¹ G_sᵀ / (N d_in),   Q = Σ_s G_sᵀ P̃⁻¹ G_s / (N d_out).
    Returns (P, Q, rel_change) with P, Q undamped (vectors if diag) and rel_change the relative Frobenius change of
    (P/λmax(P)) in the last iteration."""
    N, d_out, d_in = Gs.shape
    dev = Gs.device

    from .spectral import lambda_max_power_iter_psd_batched

    def lmax(X):
        return lambda_max_power_iter_psd_batched(0.5 * (X + X.T), n_iters=30)[0].reshape(()).clamp_min(1e-30)

    def dinv(X):
        if X.dim() == 1:
            return 1.0 / (X / X.max().clamp_min(1e-30) + delta)
        return torch.linalg.inv(0.5 * (X + X.T) / lmax(X) + delta * torch.eye(X.shape[0], device=dev))
    P = torch.ones(d_out, device=dev) if diag else torch.eye(d_out, device=dev)
    Q = torch.ones(d_in, device=dev) if diag else torch.eye(d_in, device=dev)
    rel = None
    for _ in range(iters):
        Qi = dinv(Q)
        GQ = Gs * Qi if diag else Gs @ Qi
        Pn = (GQ * Gs).sum((0, 2)) / (N * d_in) if diag else torch.einsum("noi,npi->op", GQ, Gs) / (N * d_in)
        del GQ
        norm = lambda X: X / (X.max().clamp_min(1e-30) if diag else lmax(X))
        rel = ((norm(Pn) - norm(P)).norm() / norm(Pn).norm()).item()
        P = Pn
        Pi = dinv(P)
        PG = Pi[None, :, None] * Gs if diag else Pi @ Gs
        Q = (PG * Gs).sum((0, 1)) / (N * d_out) if diag else torch.einsum("noi,noj->ij", PG, Gs) / (N * d_out)
        del PG
    return P, Q, rel


def two_side_direction(X: torch.Tensor, side: str, Pr, Pd, precision: str = "fp32") -> torch.Tensor:
    """Both sides conditioned, each operator inside and outside the polar, unit Frobenius:
    A (r x d_in): Pr polar(Pr X Pd) Pd;  B (d_out x r): Pd polar(Pd X Pr) Pr. Pr acts on r (vector or r x r), Pd on d
    (vector or matrix). PoLoRA's kl-diag-polar-lora direction is Pr = C^-1/2 (C_B = Bᵀ P B, C_A = A Q Aᵀ, relative
    damping) and Pd = the damped diagonal Q^-1/2 / P^-1/2."""
    def left(P, Y):
        return P[:, None] * Y if P.dim() == 1 else P @ Y

    def right(Y, P):
        return Y * P[None, :] if P.dim() == 1 else Y @ P
    X = X.float()
    if side == "A":
        Z = right(left(Pr, X), Pd)
        D = right(left(Pr, _polar_express(Z.unsqueeze(0), precision)[0]), Pd)
    else:
        Z = right(left(Pd, X), Pr)
        D = right(left(Pd, _polar_express(Z.unsqueeze(0), precision)[0]), Pr)
    return D / D.norm().clamp_min(1e-30)
