"""Deterministic equivalent for the polar-step error of a damped, sample-estimated metric.

Setting (``docs/notes/noise_deteq.md``).  All matrices are diagonal in the eigenbasis of the true metric ``T``
(eigenvalues ``lam``), except the estimate:

    S       = (1/n) sum_i g_i^T g_i,  g_i ~ N(0, T),  gamma = d / n,
    Qh      = S + mu I,  mu = delta * tr(T) / d          (tr S / d concentrates on tr T / d),
    T_ref   = diag(tref)                                  (reference metric, commuting with T, e.g. ca T + cb I),
    A       = T_ref^{1/2} Qh^{-1} T_ref^{1/2},  K = A^{-1},
    step    Delta = msign(M Qh^{-1/2}) Qh^{-1/2},  M = G T_ref^{1/2},  G r x d iid N(0, 1),
    ref     Delta_ref = msign(M T_ref^{-1/2}) T_ref^{-1/2},
    J_W     = 1 - E cos_W(Delta, Delta_ref),  <X, Y>_W = tr(X W Y^T),  W diagonal in T's basis.

``lora_playground.polar_deteq`` gives J given A as a function of the pairs (a_j, w_j), w_j = u_j^T F u_j with
F = T_ref^{-1/2} W T_ref^{-1/2}; every quantity it needs is a trace tr(F (K + m)^{-1}) or tr((K + m)^{-1}) at real
m >= 0.  Since (K + m)^{-1} = T_ref^{1/2} (S + mu + m T_ref)^{-1} T_ref^{1/2} and S + B with B commuting with T has the
deterministic equivalent (B + T / (1 + e))^{-1} (generalised Marchenko-Pastur / Silverstein), every trace is explicit:

    g_F(m) = sum_i F_i tref_i / D_i(m),   D_i(m) = mu + m tref_i + lam_i / (1 + e(m)),
    e(m)   = (gamma / d) sum_i lam_i / D_i(m).

No eigenvector-overlap approximation is needed: the overlaps of Qh's eigenvectors with T's enter only through these
traces, whose deterministic equivalents are first order.  float64 throughout; fixed points asserted converged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from lora_playground.polar_deteq import U_MAX, U_STEP, m_I

GEOMETRIES = ("fro", "tref", "T")


@dataclass
class NoiseDeteq:
    J: float  # finite-r deterministic equivalent
    J_small_r: float  # r/d -> 0 limit: 1 - g_F(0) / sqrt(-g_F'(0) tr F)
    num: float  # E tr(Delta W Delta_ref^T)
    norm_Q: float  # E ||Delta||_W^2
    norm_ref: float  # E ||Delta_ref||_W^2
    tau: float
    mu: float


def weight_F(lam: np.ndarray, tref: np.ndarray, geometry: str) -> np.ndarray:
    """F = T_ref^{-1/2} W T_ref^{-1/2} (diagonal): Frobenius W = I, 'tref' W = T_ref (the toy's weighting), 'T' W = T."""
    if geometry == "fro":
        return 1.0 / tref
    if geometry == "tref":
        return np.ones_like(tref)
    if geometry == "T":
        return lam / tref
    raise ValueError(f"geometry must be one of {GEOMETRIES}, got {geometry!r}")


def solve_e(lam, tref, gamma, mu, m, tol=1e-15, iters=200, chunk=512):
    """e(m) solving e = (gamma/d) sum_i lam_i (1+e) / (Dp_i (1+e) + lam_i), Dp = mu + m tref, vectorised over m.

    F(e) = e - R(e) with R increasing and concave, so F is convex and Newton started at an upper bound e_hi
    (F(e_hi) >= 0) decreases monotonically to the unique root.  e_hi = (gamma/d) sum lam / Dp (each term of R is
    below lam / Dp), and for gamma < 1 also gamma / (1 - gamma) (each term is below 1 + e)."""
    lam = np.asarray(lam, np.float64)
    tref = np.asarray(tref, np.float64)
    m = np.atleast_1d(np.asarray(m, np.float64))
    d = lam.size
    c = gamma / d
    if gamma == 0:  # infinitely many samples: S = T exactly
        return np.zeros_like(m)
    out = np.empty_like(m)
    for s0 in range(0, m.size, chunk):
        mm = m[s0:s0 + chunk]
        Dp = mu + mm[:, None] * tref[None, :]
        with np.errstate(divide="ignore"):
            hi = c * np.sum(np.where(lam > 0, lam / Dp, 0.0), axis=1)
        if gamma < 1:
            hi = np.minimum(hi, gamma / (1.0 - gamma))
        assert np.all(np.isfinite(hi)), "e(m) unbounded: need mu > 0 or m > 0 when gamma >= 1"
        e = hi.copy()
        for _ in range(iters):
            D1 = Dp * (1.0 + e[:, None]) + lam[None, :]
            R = c * np.sum(lam * (1.0 + e[:, None]) / D1, axis=1)
            dR = c * np.sum(lam**2 / D1**2, axis=1)
            step = (e - R) / (1.0 - dR)
            e_new = np.maximum(e - step, 0.0)
            done = np.abs(e_new - e) <= tol * np.maximum(e_new, 1e-300)
            e = e_new
            if np.all(done):
                break
        D1 = Dp * (1.0 + e[:, None]) + lam[None, :]
        R = c * np.sum(lam * (1.0 + e[:, None]) / D1, axis=1)
        resid = np.abs(e - R) / np.maximum(e, 1e-300)
        assert resid.max() < 1e-11, f"e(m) Newton not converged: {resid.max():.2e}"
        out[s0:s0 + chunk] = e
    return out


def traces(lam, tref, gamma, mu, m, Fs):
    """(e(m), [g_F(m) for F in Fs], g_1(m)) with g_F(m) = sum F tref / D(m) ~ tr(F (K + m)^{-1})."""
    m = np.atleast_1d(np.asarray(m, np.float64))
    e = solve_e(lam, tref, gamma, mu, m)
    D = mu + m[:, None] * tref[None, :] + lam[None, :] / (1.0 + e[:, None])
    g = [np.sum(F * tref / D, axis=1) for F in Fs]
    g1 = np.sum(tref / D, axis=1)
    return e, g, g1


def dtrace(lam, tref, gamma, mu, m, F, e=None):
    """d/dm g_F(m) of the deterministic equivalent (= -tr(F (K + m)^{-2}) at leading order).  Scalar m -> float;
    array m -> array (e: optional precomputed e(m))."""
    scalar = np.ndim(m) == 0
    m = np.atleast_1d(np.asarray(m, np.float64))
    d = lam.size
    e = solve_e(lam, tref, gamma, mu, m) if e is None else np.atleast_1d(e)
    ep = (1.0 + e)[:, None]
    D = mu + m[:, None] * tref[None, :] + lam[None, :] / ep
    c = gamma / d
    stab = 1.0 - c * np.sum(lam**2 / (D**2 * ep**2), axis=1)
    assert np.all(stab > 0), f"unstable deterministic equivalent (1 - R'(e) = {stab.min():.3e})"
    de = (-c * np.sum(lam * tref / D**2, axis=1) / stab)[:, None]
    out = -np.sum(F * tref * (tref - lam * de / ep**2) / D**2, axis=1)
    return float(out[0]) if scalar else out


def solve_tau(lam, tref, gamma, mu, r, iters=120):
    """tau > 0 with m g_1(m) = r (polar_deteq's tau equation sum tau a / (1 + tau a) = r)."""
    g10 = traces(lam, tref, gamma, mu, 0.0, [])[2][0]
    m0 = r / g10
    lo, hi = np.log(m0) - 40.0, np.log(m0) + 60.0

    def f(lm):
        m = np.exp(lm)
        return m * traces(lam, tref, gamma, mu, m, [])[2][0] - r

    assert f(lo) < 0 and f(hi) > 0, "tau bracket failed"
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    tau = float(np.exp(0.5 * (lo + hi)))
    assert abs(f(np.log(tau))) / r < 1e-10, "tau not converged"
    return tau


def noise_deteq(lam, tref, gamma, delta, r, geometry="fro", v_step=0.1, t_floor=1e-11):
    """Predicted J (finite r and the small-r limit) for the damped sample metric; see the module docstring.

    lam: eigenvalues of T (>= 0); tref: T_ref's eigenvalues in the same basis (> 0); gamma = d / n (0 allowed: the
    noiseless damped metric T + mu I); delta >= 0 relative damping (mu = delta * mean(lam); delta > 0 needed for
    gamma >= 1); r < d the momentum rank."""
    lam = np.asarray(lam, np.float64)
    tref = np.asarray(tref, np.float64)
    d = lam.size
    assert tref.shape == (d,) and np.all(tref > 0) and np.all(lam >= 0) and 0 < r < d
    mu = float(delta * lam.mean())
    F = weight_F(lam, tref, geometry)
    trF = float(F.sum())
    # small-r limit: 1 - tr(F A) / sqrt(tr(F A^2) tr F)
    gF0 = traces(lam, tref, gamma, mu, 0.0, [F])[1][0][0]
    J_small = j_small_r(lam, tref, gamma, delta, geometry)
    tau = solve_tau(lam, tref, gamma, mu, r)
    gFt = traces(lam, tref, gamma, mu, tau, [F])[1][0][0]
    norm_Q = float(gF0 - gFt)  # sum a^2 w tau / (1 + tau a) = tr(F A) - tr(F (K + tau)^{-1})
    norm_ref = r / d * trF
    trA = traces(lam, tref, gamma, mu, 0.0, [])[2][0]
    # cross term: N = pi^-2 int dt t^{-1/2} m_A(t) g_F(m_A(t)) Kint(t), parametrised by m = tau * expit(v):
    # t(m) = r / m - g_1(m) decreases from ~tr(A) e^{-v} (v -> -inf) to 0 (v -> inf).
    u = np.arange(-U_MAX, U_MAX + 0.5 * U_STEP, U_STEP)
    s = float(d) * np.exp(u)
    s1 = s * (1.0 + m_I(d, r, s))
    # Integrate in v on a uniform grid: dt = |dt/dm| dm, dm/dv = m (1 - expit(v)), dt/dm = -r / m^2 - g_1'(m).
    # The integrand is smooth and decays like e^{-|v|/2} at both ends (t ~ tr(A) e^{-v}), so the uniform
    # trapezoid converges fast; the grid stops where t = t_floor tr(A) (below that, r / m - g_1 loses digits to
    # cancellation) and the two tails are added in closed form.
    # Large-t end: the closed-form tail needs m_A(t) a_j << 1 for every j; a_max ~ max_i tref_i / D_i(0) (the
    # equivalent's diagonal), so start where tau e^v a_max <= 1e-14.
    e0 = solve_e(lam, tref, gamma, mu, np.array([0.0]))[0]
    a_max = float(np.max(tref / (mu + lam / (1.0 + e0))))
    v_min = min(-45.0, np.log(1e-14 / (tau * a_max)))
    v = np.arange(v_min, np.log(1.0 / t_floor) + 8.0, v_step)
    m = tau * expit(v)
    e, (gF,), g1 = traces(lam, tref, gamma, mu, m, [F])
    t = r / m - g1
    keep = t > t_floor * trA
    assert keep[0] and not keep[-1] and np.all(np.diff(keep.astype(int)) <= 0), "t(v) grid does not bracket t_floor"
    m, gF, g1, t, e, v = m[keep], gF[keep], g1[keep], t[keep], e[keep], v[keep]
    assert np.all(np.diff(t) < 0), "t(v) not decreasing"
    dtdv = (r / m**2 + dtrace(lam, tref, gamma, mu, m, np.ones_like(lam), e=e)) * m * (1.0 - expit(v))  # = -dt/dv
    S0 = d - m * g1
    Kint = U_STEP * np.sum(np.sqrt(s)[None, :] / (s1[None, :] + S0[:, None]), axis=1)
    core = m * gF * Kint  # integrand without t^{-1/2}
    y = core / np.sqrt(t) * dtdv  # integrand in dv
    main = v_step * (np.sum(y) - 0.5 * (y[0] + y[-1]))
    # tails: core ~ constant as t -> 0 (int_0^{t_min} t^{-1/2} core dt); core ~ C / t as t -> inf (int = 2 sqrt(t) core)
    tail = 2.0 * np.sqrt(t[-1]) * core[-1] + 2.0 * np.sqrt(t[0]) * core[0]
    num = float((main + tail) / np.pi**2)
    J = 1.0 - num / np.sqrt(norm_Q * norm_ref)
    return NoiseDeteq(J=float(J), J_small_r=float(J_small), num=num, norm_Q=norm_Q, norm_ref=norm_ref, tau=tau, mu=mu)


def j_small_r(lam, tref, gamma, delta, geometry="tref"):
    """Small-r limit only: 1 - tr(F A) / sqrt(tr(F A^2) tr F); T_ref-weighted it is 1 - mean(c) / rms(c),
    c = eig(Qh^-1 T_ref)."""
    lam = np.asarray(lam, np.float64)
    tref = np.asarray(tref, np.float64)
    F = weight_F(lam, tref, geometry)
    assert delta >= 0, "delta must be >= 0"
    mu = delta * lam.mean()
    g0 = traces(lam, tref, gamma, mu, 0.0, [F])[1][0][0]
    return float(1.0 - g0 / np.sqrt(-dtrace(lam, tref, gamma, mu, 0.0, F) * F.sum()))


def small_r_kappa_form(lam, tref, gamma, kappa, geometry="tref"):
    """The small-r limit in closed form, parametrised by the effective damping kappa = mu (1 + e(0)) > 0.

    With x_i = lam_i / (lam_i + kappa), phi_1 = mean(x), phi_2 = mean(x^2), the fixed point gives
    e / (1 + e) = gamma phi_1, so mu = kappa (1 - gamma phi_1), and (the factor 1 + e cancels)
        J = 1 - sum F t / (lam + kappa)
              / sqrt(tr F [sum F t^2 / (lam + kappa)^2 + gamma / (1 - gamma phi_2) mean(lam t / (lam + kappa)^2)
                                                       sum F lam t / (lam + kappa)^2]).
    For T_ref = T, W = T_ref: J = 1 - sqrt(phi_1^2 / phi_2 - gamma phi_1^2).  Returns (J, delta); delta < 0 means
    kappa is below the smallest reachable effective damping (gamma phi_1(kappa) >= 1)."""
    lam = np.asarray(lam, np.float64)
    tref = np.asarray(tref, np.float64)
    F = weight_F(lam, tref, geometry)
    lk = lam + kappa
    x = lam / lk
    p1, p2 = x.mean(), np.mean(x * x)
    if gamma * p1 >= 1.0:  # no mu >= 0 reaches this kappa (and 1 - gamma phi_2 may be <= 0)
        return float("nan"), float(kappa * (1.0 - gamma * p1) / lam.mean())
    noise = gamma / (1.0 - gamma * p2) * np.mean(lam * tref / lk**2) * np.sum(F * lam * tref / lk**2)
    J = 1.0 - np.sum(F * tref / lk) / np.sqrt(F.sum() * (np.sum(F * tref**2 / lk**2) + noise))
    return float(J), float(kappa * (1.0 - gamma * p1) / lam.mean())


def delta_star_small_gamma(lam, gamma):
    """Small-gamma asymptote of delta* for T_ref = T, W = T_ref, small r.  Expanding x_i = 1 - kappa / lam_i + ... in
    J = 1 - sqrt(phi_1^2 / phi_2 - gamma phi_1^2) gives phi_1^2 / phi_2 - gamma phi_1^2
    = 1 - gamma - kappa^2 var(1/lam) + 2 gamma kappa mean(1/lam) + O(kappa^3, gamma kappa^2), so
        kappa* = gamma mean(1/lam) / var(1/lam),   delta* = kappa* (1 - gamma phi_1(kappa*)) / mean(lam).
    Valid while kappa* << min(lam) (all directions barely damped)."""
    lam = np.asarray(lam, np.float64)
    il = 1.0 / lam
    kappa = gamma * il.mean() / il.var()
    dl = kappa * (1.0 - gamma * np.mean(lam / (lam + kappa))) / lam.mean()
    return float(dl) if dl > 0 else float("nan")  # nan: kappa* unreachable, the expansion has broken down


def delta_star(lam, tref, gamma, geometry="tref", small_r=True, r=8, lo=1e-6, hi=1e2, n_grid=41, refine=40):
    """argmin over delta of the predicted J (coarse log grid, then golden section on log delta); returns (delta*, J*)."""
    if small_r:
        f = lambda dl: j_small_r(lam, tref, gamma, dl, geometry)  # noqa: E731
    else:
        f = lambda dl: noise_deteq(lam, tref, gamma, dl, r, geometry).J  # noqa: E731
    grid = np.geomspace(lo, hi, n_grid)
    vals = np.array([f(x) for x in grid])
    i = int(np.argmin(vals))
    a, b = np.log(grid[max(i - 1, 0)]), np.log(grid[min(i + 1, n_grid - 1)])
    gr = (np.sqrt(5) - 1) / 2
    c, dd = b - gr * (b - a), a + gr * (b - a)
    fc, fd = f(np.exp(c)), f(np.exp(dd))
    for _ in range(refine):
        if fc < fd:
            b, dd, fd = dd, c, fc
            c = b - gr * (b - a)
            fc = f(np.exp(c))
        else:
            a, c, fc = c, dd, fd
            dd = a + gr * (b - a)
            fd = f(np.exp(dd))
    x = np.exp(0.5 * (a + b))
    return float(x), float(f(x))


def ledoit_wolf_delta(lam, gamma):
    """Oracle linear-shrinkage (Frobenius loss) level in this parametrisation: Qh ∝ S + delta (tr T / d) I with
    delta_LW = E||S - T||_F^2 / ||T - nu I||_F^2 = gamma (mean(lam^2) + d nu^2) / (d var(lam)), nu = mean(lam)."""
    lam = np.asarray(lam, np.float64)
    nu = lam.mean()
    d = lam.size
    return float(gamma * (np.mean(lam**2) + d * nu**2) / (d * np.var(lam)))


def noise_mc(lam, tref, gamma, deltas, r, n_S=4, n_G=16, seed=0, geometries=GEOMETRIES, momenta=None):
    """Monte Carlo reference in T's eigenbasis (WLOG by rotation invariance): S from n = round(d / gamma) rows,
    Qh = S + delta (tr S / d) I (as scripts/diag/damping_toy.py), exact SVD msign.  Returns, per delta, J_MC and its
    standard error per geometry, plus the small-r surrogate evaluated on each sampled Qh ('Jw_<geom>').
    momenta: optional fixed (L, r, d) momenta in T's eigenbasis replacing the Gaussian M = G T_ref^{1/2}."""
    rng = np.random.default_rng(seed)
    lam = np.asarray(lam, np.float64)
    tref = np.asarray(tref, np.float64)
    d = lam.size
    n = int(round(d / gamma))
    Ws = {g: weight_F(lam, tref, g) * tref for g in geometries}  # W diagonal: F = W / tref
    Fs = {g: weight_F(lam, tref, g) for g in geometries}
    th, tmh = np.sqrt(tref), 1.0 / np.sqrt(tref)
    acc = {dl: {g: [] for g in geometries} | {f"Jw_{g}": [] for g in geometries} for dl in deltas}

    def msign(X):
        U_, _, Vt = np.linalg.svd(X, full_matrices=False)
        return U_ @ Vt

    for _ in range(n_S):
        S = np.zeros((d, d))
        for s0 in range(0, n, 8192):
            Z = rng.standard_normal((min(8192, n - s0), d)) * np.sqrt(lam)
            S += Z.T @ Z
        S /= n
        sv, V = np.linalg.eigh(0.5 * (S + S.T))
        sv = np.clip(sv, 0.0, None)
        if momenta is None:
            G = rng.standard_normal((n_G, r, d))
            ref = msign(G) * tmh  # msign(M T_ref^{-1/2}) T_ref^{-1/2} = msign(G) T_ref^{-1/2}
            M = G * th
        else:
            M = np.asarray(momenta, np.float64)
            ref = msign(M * tmh) * tmh
        for dl in deltas:
            mu = dl * sv.mean()
            Qmh = (V * (sv + mu) ** -0.5) @ V.T
            Qi = (V / (sv + mu)) @ V.T
            st = msign(M @ Qmh) @ Qmh
            for g in geometries:
                w = Ws[g]
                num = np.einsum("bij,bij,j->b", st, ref, w)
                nq = np.einsum("bij,bij,j->b", st, st, w)
                nr = np.einsum("bij,bij,j->b", ref, ref, w)
                acc[dl][g].extend(1.0 - num / np.sqrt(nq * nr))
                F = Fs[g]
                trFA = np.sum(F * tref * np.diagonal(Qi))
                trFA2 = np.einsum("i,i,j,ij->", F, tref, tref, Qi**2)
                acc[dl][f"Jw_{g}"].append(1.0 - trFA / np.sqrt(trFA2 * F.sum()))
    out = {}
    for dl in deltas:
        row = {}
        for g in geometries:
            x = np.asarray(acc[dl][g])
            row[g] = float(x.mean())
            row[f"{g}_se"] = float(x.std(ddof=1) / np.sqrt(x.size))
            row[f"Jw_{g}"] = float(np.mean(acc[dl][f"Jw_{g}"]))
        out[dl] = row
    return out
