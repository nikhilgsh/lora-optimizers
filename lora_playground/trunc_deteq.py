"""Deterministic equivalent for the polar-step error of a truncated (diagonal + rank-k) metric from a noisy estimate.

Setting (``docs/notes/trunc_deteq.md``).  T = diag(lam) WLOG (everything is rotation invariant), S = (1/n) sum g_i^T g_i,
g_i ~ N(0, T), gamma = d / n, mu = delta * mean(lam), isotropic diagonal D = c I, c = mean(lam) + mu.  The truncated
metric keeps a window W of S's eigenpairs (s_i, u_i) and fills the rest at level z (default z = c):

    Qh = sum_{i in W} (s_i + mu) u_i u_i^T + z (I - P_W),   Qh^{-1} = phi(S),  phi = 1/(x + mu) on W, 1/z off W,
    psi(x) = 1/(x + mu) - 1/z  (phi = 1/z + psi 1_W).

W = the k sample eigenvalues with the largest KL score rho - 1 - log rho of rho = (x + mu) / c ('kl'), or the k
largest ('top').  In the sample spectrum W = {x > x_+} U {x < x_-} (plus, for gamma > 1, all or a fraction f of the
null space of S, eigenvalue 0).

Small-r errors need, for B = T_ref (diagonal t):
    F1[g, b] = sum_{i in W} g(s_i) (u_i^T B u_i)                       (first order)
    F2[g, b] = sum_{i, j in W} g(s_i) g(s_j) (u_i^T B u_j)^2              (second order)
Both are contour integrals of resolvents R(z) = (S - z)^{-1}, with the generalised Marchenko-Pastur equivalent
    R(z) ~ diag(rbar_j(z)),  rbar_j = 1 / (lam_j / w - z),  w(z) = 1 + e(z),  w - 1 = (1/n) sum_j lam_j rbar_j,
and the two-resolvent equivalent (derived in the note)
    tr(B R1 C R2) ~ sum b c rb1 rb2 + kap (1/n) (sum lam c rb1 rb2)(sum b lam rb1 rb2) / (1 - kap (1/n) sum lam^2 rb1 rb2),
    kap = 1 / (w1 w2).
Sample-eigenvalue counts use the closed-form antiderivative Psi' = tr Rbar:
    Psi(z) = -sum_j log(lam_j - z w) + (d - n) log w - n / w,   #{s_i > x} = d - Im Psi(x + i0) / pi.
float64 throughout.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ----------------------------------------------------------------------------------------------------------------
# w(z) = 1 + e(z): Newton with continuation


def _F(w, z, lam, n):
    q = lam - z * w
    F = w - 1.0 - np.sum(lam * w / q) / n
    dF = 1.0 - np.sum(lam**2 / q**2) / n
    return F, dF


def _newton(z, w, lam, n, iters=60, tol=1e-13):
    for _ in range(iters):
        F, dF = _F(w, z, lam, n)
        step = F / dF
        w = w - step
        if abs(step) <= tol * max(abs(w), 1.0):
            F, _ = _F(w, z, lam, n)
            return w, abs(F) <= 1e-10 * max(abs(w), 1.0)
    return w, False


def _branch_ok(z, w):
    # Im e has the sign of Im z (R(z) is Herglotz); on the real axis w is real (tolerate rounding)
    if z.imag > 0:
        return w.imag >= -1e-12 * abs(w)
    if z.imag < 0:
        return w.imag <= 1e-12 * abs(w)
    return True


def solve_w_path(zs, lam, n, z0=None, w0=None):
    """w(z) along an ordered path of complex z (continuation; bisects a step when Newton fails or leaves the branch).
    The path starts from z0 (default: far above the spectrum where w ~ 1)."""
    lam = np.asarray(lam, np.float64)
    zs = np.asarray(zs, np.complex128)
    scale = lam.max() * (1.0 + np.sqrt(lam.size / n)) ** 2 + lam.mean()
    if z0 is None:
        z0 = zs[0].real + 1j * 1e3 * scale
        w0, ok = _newton(z0, 1.0 + 0j, lam, n)
        assert ok
    out = np.empty(zs.size, np.complex128)
    zp, wp = z0, w0
    for i, z in enumerate(zs):
        stack = [z]
        while stack:
            zt = stack[-1]
            w, ok = _newton(zt, wp, lam, n)
            if ok and _branch_ok(zt, w):
                zp, wp = zt, w
                stack.pop()
            else:
                assert len(stack) < 60, f"continuation failed at z = {zt}"
                stack.append(0.5 * (zp + zt))
        out[i] = wp
    return out


def w_real_axis(x, lam, n, y_min_rel=1e-13):
    """w(x + i0) for real x: continuation down the vertical line from x + i H to x + i y_min."""
    scale = lam.max() * (1.0 + np.sqrt(lam.size / n)) ** 2 + lam.mean()
    ys = scale * np.geomspace(10.0, y_min_rel, 200)
    w = solve_w_path(x + 1j * ys, lam, n)
    return w[-1]


def count_above(x, lam, n, w=None):
    """#{sample eigenvalues > x} (deterministic equivalent, including the atom at 0 when x < 0)."""
    lam = np.asarray(lam, np.float64)
    d = lam.size
    if w is None:
        w = w_real_axis(x, lam, n)
    q = lam - x * w
    # Im q <= 0 and Im w >= 0 on the upper boundary: args in [-pi, 0] and [0, pi]
    arg_q = -np.arccos(np.clip(q.real / np.abs(q), -1, 1))
    arg_w = np.arccos(np.clip(w.real / abs(w), -1, 1))
    im_psi = -np.sum(arg_q) + (d - n) * arg_w - n * (1.0 / w).imag
    return d - im_psi / np.pi


# ----------------------------------------------------------------------------------------------------------------
# Contours


@dataclass
class Nodes:
    z: np.ndarray  # complex nodes
    wt: np.ndarray  # quadrature weight incl. -1/(2 pi i) dz, so sum_{s in window} g(s) u u^T ~ sum wt g(z) R(z)
    w: np.ndarray  # w(z) at the nodes


def _vertical(x, H, y_min, du, up):
    """Nodes on the vertical line Re z = x, |Im z| in [y_min, H], graded geometrically toward the real axis.
    Returns (z_upper (from H down to y_min), z_lower (from -y_min down to -H), weights for dz) in the
    direction 'up' (from -H to +H) if up else down."""
    U = np.log(H / y_min)
    m = int(np.ceil(U / du))
    u = np.linspace(0.0, U, m + 1)
    y = H * np.exp(-u)
    tw = np.full(u.size, U / m)
    tw[0] *= 0.5
    tw[-1] *= 0.5
    dy = tw * y  # |dy| for each node (trapezoid in u)
    sgn = 1.0 if up else -1.0
    z_up = x + 1j * y
    z_lo = x - 1j * y
    dz = 1j * sgn * dy
    return z_up, z_lo, dz


def rect_nodes(xl, xr, lam, n, du=0.08, n_h=160, y_min_rel=1e-12):
    """Counter-clockwise rectangle [xl, xr] x [-H, H], H = (xr - xl) / 2: encloses the sample eigenvalues in (xl, xr).
    Vertical sides graded toward the axis (they may cross the bulk); horizontal sides Gauss-Legendre."""
    H = 0.5 * (xr - xl)
    y_min = y_min_rel * H
    zs, dzs = [], []
    # right side (upward), left side (downward)
    for x, up in ((xr, True), (xl, False)):
        zu, zl, dz = _vertical(x, H, y_min, du, up)
        zs += [zu, zl]
        dzs += [dz, dz]  # same |dy| and direction sign on both halves
    # horizontal sides: top from xr to xl, bottom from xl to xr
    g, gw = np.polynomial.legendre.leggauss(n_h)
    xs = 0.5 * (xr + xl) + 0.5 * (xr - xl) * g
    zs += [xs + 1j * H, xs - 1j * H]
    dzs += [-0.5 * (xr - xl) * gw + 0j, 0.5 * (xr - xl) * gw + 0j]
    # w: solve upper-half paths with continuation, lower half by conjugation
    wl = []
    for k, zz in enumerate(zs):
        if k in (0, 2):  # upper halves of vertical sides, ordered from H down to y_min
            wl.append(solve_w_path(zz, lam, n))
        elif k in (1, 3):
            wl.append(np.conj(wl[k - 1]))
        elif k == 4:
            wl.append(solve_w_path(zz, lam, n))
        else:
            wl.append(np.conj(wl[4]))
    z = np.concatenate(zs)
    dz = np.concatenate(dzs)
    return Nodes(z=z, wt=-dz / (2j * np.pi), w=np.concatenate(wl))


def rbar(nodes, lam):
    return 1.0 / (lam[None, :] / nodes.w[:, None] - nodes.z[:, None])


# ----------------------------------------------------------------------------------------------------------------
# Atom at 0 (gamma > 1): null space of S


def atom_alpha(lam, gamma):
    """alpha with (1/d) sum lam / (lam + alpha) = 1 / gamma (gamma > 1); P0 ~ diag(alpha / (alpha + lam))."""
    lo, hi = 1e-300, lam.max() * 1e8
    for _ in range(400):
        mid = np.sqrt(lo * hi)
        if np.mean(lam / (lam + mid)) > 1.0 / gamma:
            lo = mid
        else:
            hi = mid
    return np.sqrt(lo * hi)


# ----------------------------------------------------------------------------------------------------------------
# Window selection


def kl_score(rho):
    return rho - 1.0 - np.log(rho)


def _x_branches(s, mu, c):
    """Points x_- < c - mu < x_+ where the KL score of rho = (x + mu)/c equals s (x_- may be < -mu: none)."""
    # upper root rho > 1 and lower root rho < 1 of rho - 1 - log rho = s
    lo, hi = 1.0, 1.0 + s + 10.0 * (1 + s)
    for _ in range(200):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if kl_score(m) < s else (lo, m)
    rp = 0.5 * (lo + hi)
    lo, hi = np.exp(-s - 1.0) * 1e-3, 1.0
    for _ in range(200):
        m = np.sqrt(lo * hi)
        lo, hi = (lo, m) if kl_score(m) < s else (m, hi)
    rm = np.sqrt(lo * hi)
    return rm * c - mu, rp * c - mu


@dataclass
class Window:
    x_plus: float  # top window: x > x_plus (inf: none)
    x_minus: float  # bottom bulk window: 0 < x < x_minus (-inf: none)
    atom_frac: float  # fraction of the null space selected (gamma > 1)
    n_top: float
    n_bot: float


def select_window(lam, gamma, mu, c, k, rule="kl"):
    lam = np.asarray(lam, np.float64)
    d = lam.size
    n = d / gamma
    atom = max(d - n, 0.0)
    top_edge = lam.max() * (1 + np.sqrt(gamma)) ** 2 * 1.5 + lam.mean()

    def n_above(x):
        return count_above(x, lam, n) if x < top_edge else 0.0

    if rule == "top":
        lo, hi = 0.0, top_edge
        for _ in range(60):
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if n_above(m) > k else (lo, m)
        return Window(0.5 * (lo + hi), -np.inf, 0.0, k, 0.0)
    assert rule == "kl"
    eps_x = 1e-9 * lam.mean()

    def counts(s):
        xm, xp = _x_branches(s, mu, c)
        nt = n_above(xp)
        nb = 0.0
        if xm > 0:  # bulk below xm (count_above(eps) = n_bulk when gamma > 1, d when gamma <= 1)
            nb = n_above(eps_x) - n_above(xm)
        return nt, nb, xm, xp

    s_atom = kl_score(mu / c)
    # monotone in s: total(s) = nt + nb + (atom if s < s_atom)
    def total(s):
        nt, nb, _, _ = counts(s)
        return nt + nb + (atom if (atom > 0 and s < s_atom) else 0.0)

    if atom > 0:
        nt_a, _, _, xp_a = counts(s_atom)
        if nt_a <= k <= nt_a + atom:  # threshold at the atom score: top window at xp_a, partial null space
            return Window(xp_a, -np.inf, (k - nt_a) / atom, nt_a, 0.0)
    lo, hi = 1e-12, max(s_atom if atom > 0 else 0.0, kl_score(top_edge / c)) + 50.0
    if atom > 0 and total(s_atom * (1 - 1e-12)) > k:  # threshold above the atom score
        lo = s_atom
    for _ in range(80):
        m = np.sqrt(lo * hi)
        lo, hi = (m, hi) if total(m) > k else (lo, m)
    s = np.sqrt(lo * hi)
    nt, nb, xm, xp = counts(s)
    frac = 1.0 if (atom > 0 and s < s_atom) else 0.0
    return Window(xp if nt > 0 else np.inf, xm if nb > 0 else -np.inf, frac, nt, nb)


# ----------------------------------------------------------------------------------------------------------------
# Traces


def _phi_two(nodes_a, nodes_b, lam, n, b, c_):
    """Phi_{BC}(z_a, z_b) matrix (Na x Nb), B = diag(b), C = diag(c_)."""
    ra, rb = rbar(nodes_a, lam), rbar(nodes_b, lam)
    kap = 1.0 / np.outer(nodes_a.w, nodes_b.w)
    m0 = (ra * (b * c_)) @ rb.T
    mc = (ra * (lam * c_)) @ rb.T
    mb = (ra * (b * lam)) @ rb.T
    psi0 = (ra * lam**2) @ rb.T
    return m0 + kap * mc * mb / n / (1.0 - kap * psi0 / n)


@dataclass
class TruncTraces:
    trA: float
    trA2: float
    trFA_fro: float  # tr phi(S)
    trFA2_fro: float  # tr(T_ref phi^2)
    window: Window
    n_sel: float


def trunc_traces(lam, tref, gamma, delta, k, rule="kl", z_fill=None, window=None, du=0.08, n_h=160):
    """tr A, tr A^2 (A = T_ref^{1/2} phi(S) T_ref^{1/2}) and the Frobenius small-r traces, deterministic equivalent."""
    lam = np.asarray(lam, np.float64)
    tref = np.asarray(tref, np.float64)
    d = lam.size
    n = d / gamma
    mu = delta * lam.mean()
    c = lam.mean() + mu
    z = c if z_fill is None else z_fill
    win = select_window(lam, gamma, mu, c, k, rule) if window is None else window
    top_edge = lam.max() * (1 + np.sqrt(gamma)) ** 2 * 1.5 + lam.mean()
    parts = []
    if np.isfinite(win.x_plus):
        parts.append(rect_nodes(win.x_plus, top_edge, lam, n, du, n_h))
    if np.isfinite(win.x_minus):
        # the bulk part below x_minus: cross the axis left of the bulk but right of the atom / pole -mu
        if gamma > 1:
            a_edge = _lower_bulk_edge(lam, n)
            xl = 0.5 * a_edge
        else:
            xl = -0.5 * mu
        parts.append(rect_nodes(xl, win.x_minus, lam, n, du, n_h))
    if parts:
        nd = Nodes(z=np.concatenate([p.z for p in parts]), wt=np.concatenate([p.wt for p in parts]),
                   w=np.concatenate([p.w for p in parts]))
        g = 1.0 / (nd.z + mu) - 1.0 / z
        rb = rbar(nd, lam)
        F1 = lambda gg, b: float(np.real(np.sum(nd.wt * gg * (rb @ b))))  # noqa: E731
        Phi = _phi_two(nd, nd, lam, n, tref, tref)
        wg = nd.wt * g
        F2 = float(np.real(wg @ Phi @ wg))
        f1_t, f1_t2, f1_1 = F1(g, tref), F1(g, tref**2), F1(g, np.ones(d))
        f1g2_t = F1(g * g, tref)
        nsel = float(np.real(np.sum(nd.wt * (rb @ np.ones(d)))))
    else:
        f1_t = f1_t2 = f1_1 = f1g2_t = F2 = nsel = 0.0
        nd = None
    # atom (null space of S, gamma > 1): psi(0) on a fraction f of P0
    f = win.atom_frac
    if f > 0:
        alpha = atom_alpha(lam, gamma)
        p = alpha / (alpha + lam)
        qv = lam / (alpha + lam)
        g0 = 1.0 / mu - 1.0 / z
        m0 = d - n
        trBP0 = float(np.sum(tref * p))
        trBP0B = float(np.sum(tref**2 * p**2) + np.sum(tref * p * qv) ** 2 / n / (1.0 - np.sum(qv**2) / n))
        aa = f * f * trBP0B + f * (1 - f) * trBP0**2 / m0
        f1_t += f * g0 * trBP0
        f1_t2 += f * g0 * float(np.sum(tref**2 * p))
        f1_1 += f * g0 * m0
        f1g2_t += f * g0 * g0 * trBP0
        F2 += g0 * g0 * aa
        nsel += f * m0
        if nd is not None:
            # cross atom-window: lim_{z1 -> 0} (-z1) Phi(z1, z2) = sum b c p rb2 + (1/(n alpha w2)) X Y / (1 - (1/(n alpha w2)) sum lam^2 p rb2)
            r2 = rb
            kk = 1.0 / (n * alpha * nd.w)
            X = r2 @ (lam * tref * p)
            den = 1.0 - kk * (r2 @ (lam**2 * p))
            cross = r2 @ (tref * tref * p) + kk * X * X / den
            F2 += 2.0 * f * g0 * float(np.real(np.sum(nd.wt * g * cross)))
    trA = float(np.sum(tref) / z + f1_t)
    trA2 = float(np.sum(tref**2) / z**2 + 2.0 / z * f1_t2 + F2)
    trFA = float(d / z + f1_1)
    trFA2 = float(np.sum(tref) / z**2 + 2.0 / z * f1_t + f1g2_t)
    return TruncTraces(trA, trA2, trFA, trFA2, win, nsel)


def _lower_bulk_edge(lam, n):
    """Lower edge of the bulk for gamma > 1: max over m > 0 of z(m) = -1/m + (1/n) sum lam / (1 + lam m)."""
    zf = lambda m: -1.0 / m + np.sum(lam / (1.0 + lam * m)) / n  # noqa: E731
    lo, hi = np.log(1e-8 / lam.max()), np.log(1e8 / lam.min())
    gr = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    for _ in range(300):
        c1, c2 = b - gr * (b - a), a + gr * (b - a)
        if zf(np.exp(c1)) > zf(np.exp(c2)):
            b = c2
        else:
            a = c1
    return zf(np.exp(0.5 * (a + b)))


def j_small(tr: TruncTraces, tref):
    """Small-r errors: T_ref-weighted 1 - tr A / sqrt(d tr A^2); Frobenius 1 - tr phi / sqrt(tr(T_ref phi^2) tr T_ref^-1)."""
    d = np.asarray(tref).size
    jT = 1.0 - tr.trA / np.sqrt(d * tr.trA2)
    jF = 1.0 - tr.trFA_fro / np.sqrt(tr.trFA2_fro * np.sum(1.0 / np.asarray(tref)))
    return float(jT), float(jF)


# ----------------------------------------------------------------------------------------------------------------
# Monte Carlo reference (same model, exact eigenpairs)


def trunc_mc(lam, tref, gamma, deltas, k, rules=("dense", "kl", "top"), n_S=4, seed=0, z_fill=None, r=None):
    """Per delta and rule: mean over draws of S of tr A, tr A^2, small-r J_T and J_Fro, the selected count, and
    (if r) polar_deteq_T(a, r) on the realised spectrum."""
    from lora_playground.polar_deteq import polar_deteq_T

    rng = np.random.default_rng(seed)
    lam = np.asarray(lam, np.float64)
    tref = np.asarray(tref, np.float64)
    d = lam.size
    n = int(round(d / gamma))
    th = np.sqrt(tref)
    acc = {}
    for _ in range(n_S):
        Z = rng.standard_normal((n, d)) * np.sqrt(lam)
        S = Z.T @ Z / n
        s, V = np.linalg.eigh(S)
        s = np.clip(s, 0, None)
        # null space of S (gamma > 1): set to exactly 0 and break the ties at random, so the selected part of a
        # degenerate eigenvalue is a uniformly random subspace (float rounding would otherwise pick it)
        null = s <= 1e-10 * s.max()
        s[null] = 0.0
        if null.sum() > 1:  # LAPACK's basis of the null space is not Haar: rotate it at random
            Hq = np.linalg.qr(rng.standard_normal((null.sum(), null.sum())))[0]
            V[:, null] = V[:, null] @ Hq
        perm = rng.permutation(d)
        s, V = s[perm], V[:, perm]
        for dl in deltas:
            mu = dl * s.mean()
            c = s.mean() + mu
            z = c if z_fill is None else z_fill
            for rule in rules:
                phi = 1.0 / (s + mu)
                nsel = d
                if rule != "dense":
                    rho = (s + mu) / c
                    idx = np.argsort(-(kl_score(rho) if rule == "kl" else rho), kind="stable")[:k]
                    ph = np.full(d, 1.0 / z)
                    ph[idx] = phi[idx]
                    phi = ph
                    nsel = k
                A = th[:, None] * ((V * phi) @ V.T) * th[None, :]
                a = np.linalg.eigvalsh(0.5 * (A + A.T))
                Qi_diag_t = np.sum(tref[:, None] * V**2 * phi[None, :] ** 2)  # tr(T_ref phi^2)
                row = dict(trA=a.sum(), trA2=np.sum(a * a), JT=1 - a.mean() / np.sqrt(np.mean(a * a)),
                           JF=1 - phi.sum() / np.sqrt(Qi_diag_t * np.sum(1 / tref)))
                if r is not None:
                    row["JT_r"] = polar_deteq_T(np.clip(a, 1e-300, None), r).J
                for kk, v in row.items():
                    acc.setdefault((dl, rule, kk), []).append(v)
    return {key: (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0)
            for key, v in acc.items()}


# ----------------------------------------------------------------------------------------------------------------
# Nystrom sketch: implicit-ridge surrogate


def w_at(z, lam, n):
    """w(z) at one complex point off the spectrum (continuation from far away)."""
    return solve_w_path(np.array([z], np.complex128), np.asarray(lam, np.float64), n)[0]


def nys_ridge(lam, gamma, delta, ell):
    """Implicit ridge nu of a Gaussian ell-column sketch of Rh = (S + mu)/c: tr Rh (Rh + nu)^{-1} = ell, with the
    sample-spectrum equivalent tr(S + m)^{-1} = sum_j 1 / (m + lam_j / w(-m)).  Returns (nu, c)."""
    lam = np.asarray(lam, np.float64)
    d = lam.size
    n = d / gamma
    mu = delta * lam.mean()
    c = lam.mean() + mu

    def eff(nu):
        m = mu + c * nu
        w = w_at(-m + 0j, lam, n).real
        return d - c * nu * np.sum(1.0 / (m + lam / w))

    lo, hi = 1e-14, 1e8
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if eff(mid) > ell else (lo, mid)
    return float(np.sqrt(lo * hi)), c


def nys_traces(lam, tref, gamma, delta, ell, nu=None):
    """Traces for the surrogate Qh_nys = c (nu + Rh^2)(Rh + nu)^{-1}: the sketch projector P replaced by its
    equivalent Rh (Rh + nu)^{-1} in Qh / c = I - P + Rh P (all ell sketched directions kept, filler 1).
    Qh^{-1} = phi(S) is rational in x, so phi(S) = sum_poles Res_p R(x_p): first- and two-resolvent equivalents
    at the two complex poles x_p = -mu +- i c sqrt(nu); no contour needed."""
    lam = np.asarray(lam, np.float64)
    tref = np.asarray(tref, np.float64)
    d = lam.size
    n = d / gamma
    mu = delta * lam.mean()
    if nu is None:
        nu, c = nys_ridge(lam, gamma, delta, ell)
    else:
        c = lam.mean() + mu
    sq = np.sqrt(nu)
    poles = np.array([-mu + 1j * c * sq, -mu - 1j * c * sq])
    # phi(x) = (rho + nu) / (c (rho^2 + nu)), rho = (x + mu)/c; residue in x at rho_p = +-i sqrt(nu): (rho_p + nu)/(2 rho_p).
    # phi(S) = sum_p Res_p / (S - x_p) = sum_p Res_p R(x_p).
    rho_p = np.array([1j * sq, -1j * sq])
    res = (rho_p + nu) / (2.0 * rho_p)
    wp = w_at(poles[0], lam, n)
    nd = Nodes(z=poles, wt=res, w=np.array([wp, np.conj(wp)]))
    rb = rbar(nd, lam)
    tr1 = lambda b: float(np.real(np.sum(nd.wt * (rb @ b))))  # noqa: E731  tr(B phi(S))
    trA = tr1(tref)
    trA2 = float(np.real(nd.wt @ _phi_two(nd, nd, lam, n, tref, tref) @ nd.wt))
    trphi = tr1(np.ones(d))
    trTphi2 = float(np.real(nd.wt @ _phi_two(nd, nd, lam, n, tref, np.ones(d)) @ nd.wt))  # tr(T_ref phi^2)
    return TruncTraces(trA, trA2, trphi, trTphi2, Window(np.nan, np.nan, 0.0, ell, 0.0), ell), nu


def _emp_ridge(rs, ell):
    lo, hi = 1e-14, 1e8
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if np.sum(rs / (rs + mid)) > ell else (lo, mid)
    return np.sqrt(lo * hi)


def nys_mc(lam, tref, gamma, deltas, k, ell, n_S=3, seed=0, r=None, surrogate=False):
    """Monte Carlo of the Nystrom-truncated metric (scripts/diag/sketch_toy.py with D = c I): Nystrom of
    Rh = (S + mu)/c from a Gaussian d x ell probe, k of its ell eigenpairs kept by KL score, filler 1.
    surrogate=True also scores the ridge surrogate Rh -> (nu + Rh^2)/(Rh + nu) (nu from the drawn spectrum)."""
    from lora_playground.polar_deteq import polar_deteq_T

    rng = np.random.default_rng(seed)
    lam = np.asarray(lam, np.float64)
    tref = np.asarray(tref, np.float64)
    d = lam.size
    n = int(round(d / gamma))
    th = np.sqrt(tref)
    acc = {}
    for _ in range(n_S):
        Z = rng.standard_normal((n, d)) * np.sqrt(lam)
        S = Z.T @ Z / n
        Om = rng.standard_normal((d, ell))
        for dl in deltas:
            mu = dl * np.trace(S) / d
            c = np.trace(S) / d + mu
            R = (S + mu * np.eye(d)) / c
            Y = R @ Om
            C = Om.T @ Y
            L = np.linalg.cholesky(0.5 * (C + C.T))
            Fm = np.linalg.solve(L, Y.T).T  # R_nys = Fm Fm^T
            Uf, sf, _ = np.linalg.svd(Fm, full_matrices=False)
            kv = sf**2
            idx = np.argsort(-kl_score(np.clip(kv, 1e-300, None)))[:k]
            U, K = Uf[:, idx], kv[idx]
            rows = {"nys": (np.eye(d) - U @ U.T + (U / K) @ U.T) / c}
            if surrogate:
                rs, V = np.linalg.eigh(R)
                nu = _emp_ridge(rs, ell)
                rows["sur"] = (V * ((rs + nu) / (c * (nu + rs**2)))) @ V.T
            for name, Qi in rows.items():
                A = th[:, None] * Qi * th[None, :]
                a = np.linalg.eigvalsh(0.5 * (A + A.T))
                row = dict(trA=a.sum(), trA2=np.sum(a * a), JT=1 - a.mean() / np.sqrt(np.mean(a * a)),
                           JF=1 - np.trace(Qi) / np.sqrt(np.sum(tref * np.sum(Qi * Qi, axis=1)) * np.sum(1 / tref)))
                if r is not None:
                    row["JT_r"] = polar_deteq_T(np.clip(a, 1e-300, None), r).J
                for kk, v in row.items():
                    acc.setdefault((dl, name, kk), []).append(v)
    return {key: (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0)
            for key, v in acc.items()}
