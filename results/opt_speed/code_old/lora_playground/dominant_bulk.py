"""Dominant / bulk decomposition of parameter-space vectors (AMUSE, arXiv 2605.22432, Def. 3.1-3.2).

For a symmetric curvature operator A on the flattened trained parameters (here all LoRA factors A, B) with top-k
eigenvectors u_1..u_k (largest algebraic eigenvalues), S_k = span(u_1..u_k), P_k its orthogonal projector and

    r_dom(v) = |P_k v| / |v|                     (AMUSE eq. 3: a ratio of 2-norms, r_dom² + r_bulk² = 1)

One Lanczos pass with full reorthogonalisation (nlalib.lanczos.lanczos_full) gives the basis Q (m x d); while each
basis vector q_j is produced the coefficients C[j, n] = q_j . v_n of every vector of interest v_n are recorded, so
P_k v_n = Σ_i y_i (W[:, i]ᵀ C[:, n]) with the Ritz vectors y_i = Qᵀ W[:, i] never formed
(nlalib.lanczos.ritz_top / top_subspace_ratio). Inner products of the dominant parts follow from the same
coefficients, and those of the bulk parts from the full Gram minus the dominant one:

    <P_k a, P_k b> = (Wᵀ C_a) . (Wᵀ C_b),       <P_k⊥ a, P_k⊥ b> = a . b - <P_k a, P_k b>.

The operator is built by nlalib.curvature.curvature_operator on fixed contexts (dicts of model inputs with `labels`;
logits[:, :-1] predict labels[:, 1:], positions with label -100 have weight 0), loss = token mean over all supervised
tokens of all contexts.
"""
from __future__ import annotations

import numpy as np
import torch

from nlalib.curvature import curvature_operator
from nlalib.lanczos import dot64, lanczos_full, ritz_top, top_subspace_ratio


def hf_forward(call, xb):
    """nlalib forward for a list of one HF causal-LM input dict: logits (1, T-1, V) of the next-token predictions."""
    (x,) = xb
    return call(**{k: v for k, v in x.items() if k != "labels"}).logits[:, :-1]


def context_operator(kind, model, ctx, param_names, chunk=1):
    """nlalib curvature operator ("gn" or "hessian") of the token-mean CE on contexts ctx over param_names."""
    mask = [(c["labels"][0, 1:] != -100).float() for c in ctx]
    y = [c["labels"][0, 1:] for c in ctx]
    return curvature_operator(kind, model, list(ctx), y, chunk=chunk, params=list(param_names), forward=hf_forward,
                              mask=mask)


def flatten(plist, by_id, dtype=torch.float32):
    """One flat vector over plist (the operator's parameter order) from a {id(param): tensor} map."""
    return torch.cat([by_id[id(p)].reshape(-1).to(dtype) for p in plist])


def lanczos_with_coefficients(product, V, m, *, gpu_rows=None, seed=0, log=None, log_every=16, pin_host=True):
    """lanczos_full on product(q) from a Gaussian start (dot_dtype = V's dtype), recording C[j] = V q_j. V: (n, d) on
    the operator device. Returns dict(alpha, beta, beta_last, C (m', n) float64, norm2 (n,), seconds, steps)."""
    C = []

    def prod(j, q):
        C.append(torch.mv(V, q).double().cpu().numpy())
        return product(q)
    g = torch.Generator(device=V.device).manual_seed(seed)
    v0 = torch.randn(V.shape[1], device=V.device, dtype=V.dtype, generator=g)
    out = lanczos_full(prod, v0, m, dot_dtype=V.dtype, gpu_rows=gpu_rows, log=log, log_every=log_every,
                       pin_host=pin_host)
    norm2 = np.array([dot64(v, v) for v in V])
    res = dict(alpha=out["alpha"], beta=out["beta"], beta_last=out["beta_last"], C=np.stack(C), norm2=norm2,
               seconds=out["seconds"], steps=len(out["alpha"]))
    del out
    return res


def dominant_parts(lz, k):
    """(theta (k,), resid (k,), A (k, n)): top-k Ritz values, residuals |A y - theta y|, and the coordinates
    A[:, n] = (y_i . v_n) of every recorded vector in the top-k Ritz basis."""
    th, W, res = ritz_top(lz["alpha"], lz["beta"], k, lz["beta_last"])
    return th, res, W.T @ lz["C"][:W.shape[0]]


def r_dom(lz, ks):
    """{k: r_dom of every recorded vector (n,)} (top_subspace_ratio)."""
    out = {}
    for k in ks:
        _, W, _ = ritz_top(lz["alpha"], lz["beta"], k, lz["beta_last"])
        out[k] = top_subspace_ratio(W, lz["C"], lz["norm2"])
    return out


def curvature_share(lz, ks, quad):
    """{k: f_dom of every recorded vector (n,)}: the share of the curvature energy vᵀ A v carried by the top-k Ritz
    directions, f_dom(v) = Σ_{i≤k} θ_i (y_iᵀ v)² / vᵀ A v. quad: (n,) the exact vᵀ A v (one product per vector).
    Equals 1 at k = d for exact eigenpairs; for Ritz pairs of a partial Krylov space it is the Rayleigh-Ritz value
    (P_k v)ᵀ A (P_k v) / vᵀ A v."""
    out = {}
    quad = np.asarray(quad, float)
    for k in ks:
        th, _, Ak = dominant_parts(lz, k)
        out[k] = (th[:, None] * Ak ** 2).sum(0) / quad
    return out


def consecutive_cosines(A, gram):
    """Dominant / bulk consecutive cosines of a sequence of steps Δ_0..Δ_{T-1}.
    A: (k, T) coordinates of Δ_t in the top-k Ritz basis; gram: (T, T) full inner products Δ_s . Δ_t.
    Returns dict(dom, bulk, full: (T-1,) cosines between t and t+1; sign: (T-1,) fraction of the k coordinates whose
    sign is kept from t to t+1)."""
    A = np.asarray(A, float)
    D = A.T @ A
    Bk = np.asarray(gram, float) - D

    def cos(M):
        return np.array([M[t, t + 1] / np.sqrt(M[t, t] * M[t + 1, t + 1]) for t in range(M.shape[0] - 1)])
    return dict(dom=cos(D), bulk=cos(Bk), full=cos(np.asarray(gram, float)),
                sign=np.array([np.mean(np.sign(A[:, t]) == np.sign(A[:, t + 1])) for t in range(A.shape[1] - 1)]))
