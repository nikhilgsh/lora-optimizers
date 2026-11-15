"""Batched linear algebra shared by the toy models (fp32, leading batch dimension L), plus log_softmax_cls."""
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


_GRAPHS = {}


def graphed(fn, X):
    """fn(X) through a CUDA graph captured once per (fn, shape, strides, dtype, device) and replayed afterwards. The
    replay runs the same kernels on the same values, so the result is bitwise that of fn(X); it saves the ~100 kernel
    launches of the iterative helpers below (Newton-Schulz, power iteration), which dominate the step time of the
    small toys. Falls back to eager on CPU, under autograd, or while another capture is running."""
    if not X.is_cuda or X.requires_grad or torch.cuda.is_current_stream_capturing():
        return fn(X)
    key = (fn, tuple(X.shape), X.stride(), X.dtype, X.device)
    if key not in _GRAPHS:
        static_in = torch.empty_strided(X.shape, X.stride(), dtype=X.dtype, device=X.device)
        static_in.copy_(X)
        side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):                                     # warm-up (cuBLAS handles, workspaces)
            fn(static_in)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = fn(static_in)
        _GRAPHS[key] = (graph, static_in, static_out)
    graph, static_in, static_out = _GRAPHS[key]
    static_in.copy_(X); graph.replay()
    return static_out.clone()


def _polar(X):
    return polar_tall(X) if X.shape[-2] >= X.shape[-1] else polar_tall(X.transpose(1, 2)).transpose(1, 2)


def polar(X):
    """Polar factor U V^T of each L x m x n matrix (approximate: singular values pushed into ~[0.7, 1.2])."""
    return graphed(_polar, X)


def smax(M):
    """Batched largest singular value: 30 power iterations on the small-side Gram from a ones start, floored at the
    largest row/column norm of M (a lower bound on smax), fp32."""
    return graphed(_smax, M)


def _smax(M):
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


def log_softmax_cls(z, dim=-2):
    """log_softmax over the class axis `dim` of a (..., K, n) logit tensor. float64 input (the toys' probe / eval paths)
    is computed on the transposed view with the class axis last: PyTorch's strided-axis softmax kernel is ~7x slower
    in float64 at K = n = 2048, and the result agrees to float64 rounding (~1e-16 relative). float32 input takes the
    original call unchanged, so training trajectories stay bitwise identical."""
    if z.dtype != torch.float64 or dim in (-1, z.dim() - 1):
        return torch.log_softmax(z, dim)
    return torch.log_softmax(z.transpose(dim, -1), -1).transpose(dim, -1)


def merged_step_norm(A, B, dA, dB):
    """||B dA + dB A||_F over the leading batch dims (A, dA: ... x r x n; B, dB: ... x m x r) without forming the m x n
    product, from two stacked Grams: P = [B dB], Q = [A; dA] give B^T B, B^T dB, dB^T dB and A A^T, A dA^T, dA dA^T, and
    ||U||_F^2 = <B^T B, dA dA^T> + <dB^T dB, A A^T> + 2 <B^T dB, dA A^T>. In float32 it agrees with
    matrix_norm(B @ dA + dB @ A) to ~3e-7 relative (both are within that of the float64 value) at a fraction of the cost
    when r << m, n. Used only where S is a logged quantity, never inside the update."""
    r = A.shape[-2]
    P = torch.cat([B, dB], -1); Q = torch.cat([A, dA], -2)
    G1 = P.transpose(-1, -2) @ P; G2 = Q @ Q.transpose(-1, -2)
    s2 = ((G1[..., :r, :r] * G2[..., r:, r:]).sum((-2, -1)) + (G1[..., r:, r:] * G2[..., :r, :r]).sum((-2, -1))
          + 2 * (G1[..., :r, r:] * G2[..., :r, r:].transpose(-1, -2)).sum((-2, -1)))
    return s2.clamp_min(0).sqrt()
