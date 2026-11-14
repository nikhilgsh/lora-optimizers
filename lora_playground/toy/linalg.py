"""Batched linear algebra shared by the toy models (fp32, leading batch dimension L)."""
import torch

NS = (3.4445, -4.7750, 2.0315)  # quintic Newton-Schulz coefficients (Muon)


def polar_tall(X):
    """X: L x m x n with m >= n; orthogonal polar factor by 5 quintic Newton-Schulz iterations on the n x n Gram."""
    X = X / (torch.linalg.matrix_norm(X, keepdim=True) + 1e-30)
    a, b, c = NS
    for _ in range(5):
        G = X.transpose(1, 2) @ X
        X = a * X + X @ (b * G + c * G @ G)
    return X


def polar(X):
    """Polar factor U V^T of each L x m x n matrix (approximate: singular values pushed into ~[0.7, 1.2])."""
    return polar_tall(X) if X.shape[-2] >= X.shape[-1] else polar_tall(X.transpose(1, 2)).transpose(1, 2)


def smax(M):
    """Batched largest singular value: 30 power iterations on the small-side Gram from a ones start, floored at the
    largest row/column norm of M (a lower bound on smax), fp32."""
    G = M.transpose(1, 2) @ M if M.shape[-2] >= M.shape[-1] else M @ M.transpose(1, 2)
    v = torch.ones(G.shape[0], G.shape[-1], 1, device=G.device, dtype=G.dtype)
    for _ in range(30):
        v = G @ v; v = v / (v.norm(dim=1, keepdim=True) + 1e-30)
    lam = (v * (G @ v)).sum((1, 2))
    return torch.maximum(lam.clamp_min(0).sqrt(), torch.diagonal(G, dim1=1, dim2=2).max(-1).values.clamp_min(0).sqrt())


def eigh_safe(M):
    """batched eigh, retried in float64 when the float32 solver fails to converge"""
    try:
        return torch.linalg.eigh(M)
    except torch._C._LinAlgError:
        g, V = torch.linalg.eigh(M.double())
        return g.float(), V.float()


def polar_svd(M):
    """Exact polar factor U V^T from the thin SVD, on the nonzero singular directions (singular values below 1e-6 of
    the largest map to zero, as Newton-Schulz does for a zero matrix). Used by the shared_sstar toy family."""
    U, sv, Vh = torch.linalg.svd(M, full_matrices=False)
    keep = (sv > 1e-6 * sv.amax(-1, keepdim=True).clamp_min(1e-30)).to(M.dtype)
    return (U * keep.unsqueeze(-2)) @ Vh
