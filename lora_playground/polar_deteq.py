"""Deterministic equivalent for the expected polar-step direction error.

Setting (see ``docs/notes/polar_deteq.md``): ``T`` (d x d, SPD) is the true
metric, ``Qh`` (d x d, SPD) an approximation, ``A = T^{1/2} Qh^{-1} T^{1/2}``,
``G`` an r x d matrix of iid N(0, 1) entries, momentum ``M = G T^{1/2}`` and
polar step ``Delta(Q) = msign(M Q^{-1/2}) Q^{-1/2}``.  Then

    Delta(Qh) = (G A G^T)^{-1/2} G A T^{-1/2},
    Delta(T)  = (G G^T)^{-1/2} G T^{-1/2},
    J = 1 - E[cos(Delta(Qh), Delta(T))].

Write ``A = U diag(a) U^T`` and ``w_j = (U^T T^{-1} U)_{jj}``.  By the sign
symmetry of the columns of ``G U`` the three expected traces depend only on
``(a_j, w_j)``:

    E||Delta(Qh)||^2      = sum_j a_j^2 w_j psi(a_j),  psi(a) = tau / (1 + tau a),
    E||Delta(T)||^2       = rho * sum_j w_j            (exact),
    E tr(Delta(Qh) Delta(T)^T) = sum_j a_j w_j h(a_j),

with ``sum_j a_j tau / (1 + a_j tau) = r`` and ``h`` the double integral in
``cross_kernel``.  ``J_deteq = 1 - num / sqrt(nQ * nT)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Log-variable trapezoid grid for the Stieltjes integrals X^{-1/2} =
# (1/pi) int_0^inf t^{-1/2} (X + t)^{-1} dt.  In u = log(t / scale) the
# integrand decays like exp(-|u|/2) at both ends, so |u| <= U_MAX leaves a
# truncation error ~exp(-U_MAX/2) ~ 1e-15; step U_STEP keeps the trapezoid
# discretisation error far below that (analytic integrand).
U_MAX = 70.0
U_STEP = 0.05


@dataclass
class PolarDeteq:
    J: float
    num: float  # E tr(Delta(Qh) Delta(T)^T)
    norm_Q: float  # E ||Delta(Qh)||_F^2
    norm_T: float  # E ||Delta(T)||_F^2
    J_w: float  # small-rho surrogate
    tau: float  # m_A(0) (inf when r == d)


def _sym_fn(S: np.ndarray, fn) -> np.ndarray:
    lam, V = np.linalg.eigh(S)
    assert lam.min() > 0, f"matrix not SPD (min eig {lam.min():.3e})"
    return (V * fn(lam)) @ V.T


def solve_m_A(a: np.ndarray, r: int, t: np.ndarray, iters: int = 200) -> np.ndarray:
    """Solve t m + sum_j a_j m / (1 + a_j m) = r for m > 0, vectorised over t.

    The left side is strictly increasing in m, so bisection in log m is
    globally convergent; a residual assert checks the result.  ``t = 0`` is
    allowed only for r < d (for r = d the root is m = inf).
    """
    a = np.asarray(a, dtype=np.float64)
    t = np.atleast_1d(np.asarray(t, dtype=np.float64))
    d = a.size
    assert 0 < r <= d
    assert np.all(t >= 0) and (r < d or np.all(t > 0))

    def f(m):
        am = a[None, :] * m[:, None]
        return t * m + np.sum(am / (1.0 + am), axis=1) - r

    # Bracket: f(m) < 0 at m -> 0 and f(m) > 0 for m large enough.
    lo = np.full_like(t, -80.0)
    hi = np.full_like(t, 80.0)
    for _ in range(10):  # widen the lower bracket where t m alone exceeds r (large t * tr A scales)
        bad = f(np.exp(lo)) >= 0
        if not bad.any():
            break
        lo = np.where(bad, lo - 80.0, lo)
    assert np.all(f(np.exp(lo)) < 0), "lower bracket failed"
    assert np.all(f(np.exp(hi)) > 0), "upper bracket failed (r close to d with tiny t?)"
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        pos = f(np.exp(mid)) > 0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    m = np.exp(0.5 * (lo + hi))
    # Bisection width 160 / 2^200 in log m: relative error ~1e-58, so the
    # residual check below is on floating-point error only.
    resid = np.abs(f(m)) / r
    assert resid.max() < 1e-9, f"m_A fixed point not converged: {resid.max():.2e}"
    return m


def m_I(d: int, r: int, s: np.ndarray) -> np.ndarray:
    """Closed-form root of s m + d m / (1 + m) = r (the A = I case), s > 0."""
    s = np.asarray(s, dtype=np.float64)
    b = s + d - r
    return 2.0 * r / (b + np.sqrt(b * b + 4.0 * s * r))


def cross_kernel(a: np.ndarray, r: int, step: float = U_STEP) -> np.ndarray:
    """h(a_j) ~ E[g_j^T (G G^T)^{-1/2} (G A G^T)^{-1/2} g_j], A = diag(a).

    h(a) = (1/pi^2) int int (s t)^{-1/2} m_A(t)
                 / ((s (1 + m_I(s)) + S0(t)) (1 + a m_A(t))) ds dt,
    S0(t) = sum_k 1 / (1 + a_k m_A(t)).
    """
    a = np.asarray(a, dtype=np.float64)
    d = a.size
    u = np.arange(-U_MAX, U_MAX + 0.5 * step, step)
    t = a.sum() * np.exp(u)  # eigenvalues of G A G^T are O(tr A)
    s = float(d) * np.exp(u)  # eigenvalues of G G^T are O(d)
    mA = solve_m_A(a, r, t)
    S0 = np.sum(1.0 / (1.0 + a[None, :] * mA[:, None]), axis=1)  # (Nt,)
    mI = m_I(d, r, s)
    s1 = s * (1.0 + mI)  # (Ns,)
    # Inner s-integral in log variable: ds = s du, weight s^{-1/2} s = s^{1/2}.
    K = step * np.sum(np.sqrt(s)[None, :] / (s1[None, :] + S0[:, None]), axis=1)
    # Outer t-integral: weight t^{1/2} m_A(t) K(t) / (1 + a m_A(t)).
    wt = step * np.sqrt(t) * mA * K  # (Nt,)
    h = (1.0 / (1.0 + a[:, None] * mA[None, :])) @ wt
    return h / np.pi**2


def deteq_from_spectrum(a: np.ndarray, w: np.ndarray, r: int) -> PolarDeteq:
    """Deterministic equivalent given A's eigenvalues a_j and w_j = (U^T T^{-1} U)_jj."""
    a = np.asarray(a, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    d = a.size
    assert w.shape == (d,) and np.all(a > 0) and np.all(w > 0)
    rho = r / d
    if r < d:
        tau = float(solve_m_A(a, r, np.zeros(1))[0])
        psi = tau / (1.0 + tau * a)
    else:  # G square: G^T (G A G^T)^{-1} G = A^{-1} exactly
        tau = np.inf
        psi = 1.0 / a
    norm_Q = float(np.sum(a * a * w * psi))
    norm_T = float(rho * np.sum(w))
    num = float(np.sum(a * w * cross_kernel(a, r)))
    J = 1.0 - num / np.sqrt(norm_Q * norm_T)
    # Small-rho surrogate: tr(Qh^-1) / sqrt(tr(T Qh^-2) tr(T^-1)) in (a, w) form:
    # tr(A T^-1) = sum a w, tr(A T^-1 A) = sum a^2 w, tr T^-1 = sum w.
    J_w = 1.0 - np.sum(a * w) / np.sqrt(np.sum(a * a * w) * np.sum(w))
    return PolarDeteq(J=float(J), num=num, norm_Q=norm_Q, norm_T=norm_T, J_w=float(J_w), tau=tau)


def spectrum_A(T: np.ndarray, Qh: np.ndarray) -> np.ndarray:
    """Eigenvalues of A = T^{1/2} Qh^{-1} T^{1/2} (ascending)."""
    T_half = _sym_fn(np.asarray(T, dtype=np.float64), np.sqrt)
    A = T_half @ _sym_fn(np.asarray(Qh, dtype=np.float64), lambda x: 1.0 / x) @ T_half
    return np.linalg.eigvalsh(0.5 * (A + A.T))


def polar_deteq_T(a: np.ndarray, r: int, quad_tol: float = 1e-9) -> PolarDeteq:
    """Deterministic equivalent of the T-weighted error J_T = 1 - E cos_T(Delta(Qh), Delta(T)).

    <X, Y>_T = tr(X T Y^T).  The T^{-1/2} factors of both steps cancel against T, so
    Delta(Qh) T Delta(T)^T = (G A G^T)^{-1/2} G A G^T (G G^T)^{-1/2} and J_T depends on A's
    eigenvalues ``a`` only: it is the Frobenius equivalent with every w_j = 1
    (docs/notes/polar_deteq.md, "T-weighted geometry").  Fields: num = E tr(X^{1/2} Y^{-1/2}),
    norm_Q = E ||Delta(Qh)||_T^2, norm_T = E ||Delta(T)||_T^2 = r (exact), J_w = 1 - mean(a)/rms(a).

    Convergence: the tau / m_A fixed points assert their residuals (solve_m_A); the cross-kernel
    quadrature is re-run at twice the step and must agree to ``quad_tol`` (relative).
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    assert np.all(np.isfinite(a)) and np.all(a > 0), "A must be SPD"
    p = deteq_from_spectrum(a, np.ones_like(a), r)
    num2 = float(np.sum(a * cross_kernel(a, r, step=2 * U_STEP)))
    assert abs(num2 - p.num) <= quad_tol * abs(p.num), f"cross-kernel quadrature not converged: {num2} vs {p.num}"
    assert abs(p.norm_T - r) <= 1e-12 * r
    return p


def polar_deteq(T: np.ndarray, Qh: np.ndarray, r: int) -> PolarDeteq:
    """Predicted J and the three expected traces for metrics T (true) and Qh."""
    T = np.asarray(T, dtype=np.float64)
    Qh = np.asarray(Qh, dtype=np.float64)
    T_half = _sym_fn(T, np.sqrt)
    A = T_half @ _sym_fn(Qh, lambda x: 1.0 / x) @ T_half
    A = 0.5 * (A + A.T)
    a, U = np.linalg.eigh(A)
    T_inv = _sym_fn(T, lambda x: 1.0 / x)
    w = np.einsum("ij,ik,kj->j", U, T_inv, U)
    return deteq_from_spectrum(a, w, r)


def j_w(T: np.ndarray, Qh: np.ndarray) -> float:
    """Small-rho limit 1 - tr(Qh^-1) / sqrt(tr(T Qh^-2) tr(T^-1))."""
    Qi = _sym_fn(np.asarray(Qh, dtype=np.float64), lambda x: 1.0 / x)
    Ti = _sym_fn(np.asarray(T, dtype=np.float64), lambda x: 1.0 / x)
    return float(1.0 - np.trace(Qi) / np.sqrt(np.trace(T @ Qi @ Qi) * np.trace(Ti)))


def polar_mc(T: np.ndarray, Qh: np.ndarray, r: int, n_draws: int, seed: int = 0, batch: int = 8) -> dict:
    """Monte Carlo reference: exact SVD msign of M Q^{-1/2}, M = G T^{1/2}.

    Keys without suffix: Frobenius geometry; ``*_T``: the T-weighted geometry tr(X T Y^T)."""
    rng = np.random.default_rng(seed)
    T = np.asarray(T, dtype=np.float64)
    d = T.shape[0]
    T_half = _sym_fn(T, np.sqrt)
    Qh_mhalf = _sym_fn(np.asarray(Qh, dtype=np.float64), lambda x: x**-0.5)
    T_mhalf = _sym_fn(T, lambda x: x**-0.5)

    def msign(X):
        Uu, _, Vt = np.linalg.svd(X, full_matrices=False)
        return Uu @ Vt

    cos, num, nQ, nT = [], [], [], []
    cosT, numT, nQT, nTT = [], [], [], []
    done = 0
    while done < n_draws:
        b = min(batch, n_draws - done)
        G = rng.standard_normal((b, r, d))
        M = G @ T_half
        DQ = msign(M @ Qh_mhalf) @ Qh_mhalf
        DT = msign(M @ T_mhalf) @ T_mhalf
        n_ = np.einsum("bij,bij->b", DQ, DT)
        q_ = np.einsum("bij,bij->b", DQ, DQ)
        t_ = np.einsum("bij,bij->b", DT, DT)
        cos.append(n_ / np.sqrt(q_ * t_))
        num.append(n_)
        nQ.append(q_)
        nT.append(t_)
        # T-weighted geometry <X, Y>_T = tr(X T Y^T), computed directly (no algebraic simplification)
        DQT, DTT = DQ @ T, DT @ T
        nt_ = np.einsum("bij,bij->b", DQT, DT)
        qt_ = np.einsum("bij,bij->b", DQT, DQ)
        tt_ = np.einsum("bij,bij->b", DTT, DT)
        cosT.append(nt_ / np.sqrt(qt_ * tt_))
        numT.append(nt_)
        nQT.append(qt_)
        nTT.append(tt_)
        done += b
    cos, num, nQ, nT = (np.concatenate(x) for x in (cos, num, nQ, nT))
    cosT, numT, nQT, nTT = (np.concatenate(x) for x in (cosT, numT, nQT, nTT))
    n = cos.size
    return {
        "J": float(1.0 - cos.mean()),
        "J_se": float(cos.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
        "J_ratio": float(1.0 - num.mean() / np.sqrt(nQ.mean() * nT.mean())),
        "num": float(num.mean()),
        "norm_Q": float(nQ.mean()),
        "norm_T": float(nT.mean()),
        "n": n,
        "J_T": float(1.0 - cosT.mean()),
        "J_T_se": float(cosT.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
        "J_T_ratio": float(1.0 - numT.mean() / np.sqrt(nQT.mean() * nTT.mean())),
        "num_T": float(numT.mean()),
        "norm_Q_T": float(nQT.mean()),
        "norm_T_T": float(nTT.mean()),
    }


def _solve_m_A_torch(a, r, t, iters=200):
    """solve_m_A in torch (float64), differentiable in ``a``: bisection without grad, then one Newton step whose
    gradient is the implicit-function derivative dm/da = -(df/da) / (df/dm) at the root."""
    import torch
    with torch.no_grad():
        ad = a.detach()
        f = lambda m: t * m + (ad[None, :] * m[:, None] / (1.0 + ad[None, :] * m[:, None])).sum(1) - r
        lo, hi = torch.full_like(t, -80.0), torch.full_like(t, 80.0)
        for _ in range(10):
            bad = f(lo.exp()) >= 0
            if not bad.any():
                break
            lo = torch.where(bad, lo - 80.0, lo)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            pos = f(mid.exp()) > 0
            hi, lo = torch.where(pos, mid, hi), torch.where(pos, lo, mid)
        m0 = (0.5 * (lo + hi)).exp()
    am = a[None, :] * m0[:, None]
    fval = t * m0 + (am / (1.0 + am)).sum(1) - r
    fprime = t + (a[None, :] / (1.0 + am) ** 2).sum(1)
    return m0 - fval / fprime.detach()


def polar_deteq_T_torch(a, r):
    """Torch (float64, autograd) version of polar_deteq_T(a, r).J for r < d: the T-weighted finite-r deterministic
    equivalent as a differentiable function of A's spectrum ``a``. The quadrature grid scale is detached (the
    integral does not depend on it)."""
    import torch
    d = a.numel()
    assert 0 < r < d
    one = torch.zeros(1, dtype=a.dtype, device=a.device)
    tau = _solve_m_A_torch(a, r, one)[0]
    norm_Q = (a * a * tau / (1.0 + tau * a)).sum()
    u = torch.arange(-U_MAX, U_MAX + 0.5 * U_STEP, U_STEP, dtype=a.dtype, device=a.device)
    t = a.detach().sum() * u.exp()
    s = float(d) * u.exp()
    mA = _solve_m_A_torch(a, r, t)
    S0 = (1.0 / (1.0 + a[None, :] * mA[:, None])).sum(1)
    b = s + d - r
    mI = 2.0 * r / (b + torch.sqrt(b * b + 4.0 * s * r))
    s1 = s * (1.0 + mI)
    K = U_STEP * (s.sqrt()[None, :] / (s1[None, :] + S0[:, None])).sum(1)
    wt = U_STEP * t.sqrt() * mA * K
    h = (1.0 / (1.0 + a[:, None] * mA[None, :])) @ wt / np.pi ** 2
    num = (a * h).sum()
    return 1.0 - num / torch.sqrt(norm_Q * r)
