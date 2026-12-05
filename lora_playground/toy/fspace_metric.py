"""Function-space linear toy for the d-side metric question (y_theta_derivation rev 3).

Model: outputs o = sum_s J_s w_s (n outputs), residual r, per-step gradient g = J^T r + xi, Cov xi = J^T J / N
(Fisher identity), step w_s <- w_s - e_t Y_s g_s, linear-decay schedule. Exact expected final loss
L_T = 1/2 (|m_T|^2 + tr V_T) by the moment recursion in output space (no sampling):
    m <- (I - e K) m,  V <- (I - e K) V (I - e K)^T + e^2 K^2 / N,  K = sum_s J_s Y_s J_s^T.
Per-side step norm (merged Frobenius rule, constant-statistics premise): tr(Y_s T_s Y_s) = 1 with
T_s = J_s^T (r0 r0^T + I/N) J_s the side's initial gradient second moment; the global lr multiplies e_t.

Sides share a power-law output basis, so the noise step of one side is coherent with the others (m >> 1), as in the
real model (results/head_xf: side medians 16-256).
"""
import math

import torch

f64 = torch.float64


def make_problem(n=120, n_sides=24, d=24, alpha_out=1.2, alpha_sig=0.6, snr_scale=1.0, N=200.0, coherence=0.95,
                 seed=0):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=f64))
    scale = torch.arange(1, n + 1, dtype=f64) ** (-alpha_out / 2)
    J = []
    shared = torch.randn(n, d, generator=g, dtype=f64)
    for _ in range(n_sides):
        R = coherence * shared + math.sqrt(1 - coherence ** 2) * torch.randn(n, d, generator=g, dtype=f64)
        J.append(Q @ (scale[:, None] * R) / math.sqrt(n))
    amp = torch.arange(1, n + 1, dtype=f64) ** (-alpha_sig / 2) * torch.randn(n, generator=g, dtype=f64)
    r0 = snr_scale * Q @ amp
    return {"J": J, "r0": r0, "N": N, "n": n, "d": d}


def side_T(P):
    n, N, r0 = P["n"], P["N"], P["r0"]
    S2 = torch.outer(r0, r0) + torch.eye(n, dtype=f64) / N
    return [Js.T @ S2 @ Js for Js in P["J"]]


def normalize(Ys, Ts):
    """Scale each Y_s so tr(Y_s T_s Y_s) = 1 (per-side step norm)."""
    return [Y / torch.sqrt(torch.trace(Y @ T @ Y)) for Y, T in zip(Ys, Ts)]


def final_loss(P, Ys, lr, T_run):
    J, r0, N, n = P["J"], P["r0"], P["N"], P["n"]
    K = sum(Js @ Y @ Js.T for Js, Y in zip(J, Ys))
    if not torch.is_tensor(lr):
        if lr * torch.linalg.eigvalsh(K)[-1].item() >= 2.0:   # unstable linear recursion: not a valid run
            return torch.tensor(float("inf"), dtype=f64)
    K2 = K @ K / N
    I = torch.eye(n, dtype=f64)
    m, V = r0.clone(), torch.zeros(n, n, dtype=f64)
    for t in range(T_run):
        e = lr * (1 - t / T_run)
        A = I - e * K
        m = A @ m
        V = A @ V @ A.T + e * e * K2
    return 0.5 * (m @ m + torch.trace(V))


def tuned(P, Ys, T_run, lrs):
    """Final loss at the best lr on a log grid, then golden-section refinement in log lr; returns (L, lr)."""
    vals = [final_loss(P, Ys, lr, T_run).item() for lr in lrs]
    i = min(range(len(vals)), key=vals.__getitem__)
    lo, hi = math.log(lrs[max(i - 1, 0)]), math.log(lrs[min(i + 1, len(lrs) - 1)])
    gr = (math.sqrt(5) - 1) / 2
    a, b = hi - gr * (hi - lo), lo + gr * (hi - lo)
    fa, fb = final_loss(P, Ys, math.exp(a), T_run).item(), final_loss(P, Ys, math.exp(b), T_run).item()
    for _ in range(25):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - gr * (hi - lo); fa = final_loss(P, Ys, math.exp(a), T_run).item()
        else:
            lo, a, fa = a, b, fb
            b = lo + gr * (hi - lo); fb = final_loss(P, Ys, math.exp(b), T_run).item()
    x = a if fa < fb else b
    return min(fa, fb), math.exp(x), (i in (0, len(lrs) - 1))


def damped(Ts, theta):
    """(T_s + theta * mean-eig(T_s) I)^-1 per side."""
    out = []
    for T in Ts:
        d = T.shape[0]
        out.append(torch.linalg.inv(T + theta * torch.trace(T) / d * torch.eye(d, dtype=f64)))
    return out


def oracle(P, Ts, T_run, lr0, iters=400, init=None):
    """Unrestricted per-side PSD metric minimizing L_T at fixed per-side norm, lr optimized jointly (autograd)."""
    Zs = [torch.linalg.cholesky(Y).clone().requires_grad_(True) for Y in (init or damped(Ts, 1e-2))]
    Y0 = normalize([Z.detach() @ Z.detach().T for Z in Zs], Ts)
    lmax0 = torch.linalg.eigvalsh(sum(Js @ Y @ Js.T for Js, Y in zip(P["J"], Y0)))[-1].item()
    q = min(max(lr0 * lmax0 / 1.9, 1e-6), 1 - 1e-6)
    loglr = torch.tensor(math.log(q / (1 - q)), dtype=f64, requires_grad=True)   # logit of lr / lr_max
    opt = torch.optim.Adam(Zs + [loglr], lr=2e-2)
    best = (float("inf"), None, None)
    for it in range(iters):
        opt.zero_grad()
        Ys = normalize([Z @ Z.T for Z in Zs], Ts)
        K = sum(Js @ Y @ Js.T for Js, Y in zip(P["J"], Ys))
        lr_max = 1.9 / torch.linalg.eigvalsh(K)[-1]                 # stability cap, differentiable
        lr = lr_max * torch.sigmoid(loglr)
        L = final_loss(P, Ys, lr, T_run)
        L.backward()
        opt.step()
        if L.item() < best[0]:
            best = (L.item(), [Y.detach().clone() for Y in Ys], lr.item())
    return best


def gains(Y, T):
    """Gain of Y along T's eigenvectors (descending), and the eigenvalues."""
    w, V = torch.linalg.eigh(T)
    w, V = w.flip(0), V.flip(1)
    return w, torch.einsum("ij,jk,ki->i", V.T, Y, V)


def noise_coherence(P, Ys):
    """m per side = median over T-eigendirections of v^T (H Y H)_ss v / (N kappa tau y), as head_xf."""
    J, N = P["J"], P["N"]
    K = sum(Js @ Y @ Js.T for Js, Y in zip(J, Ys))
    out = []
    for Js, Y in zip(J, Ys):
        T = Js.T @ Js / N
        w, V = torch.linalg.eigh(T)
        num = torch.einsum("ij,jk,ki->i", V.T, Js.T @ K @ Js, V)          # v^T J_s^T K J_s v = v^T (HYH)_ss v
        own = torch.einsum("ij,jk,ki->i", V.T, Js.T @ Js @ Y @ Js.T @ Js, V)
        out.append((num / own).median().item())
    return out
