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
