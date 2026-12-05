"""Numeric check of docs/notes/optimal_metric.md on a synthetic whole-network noisy quadratic.

Model (the note's Section 1): NL layers, each a D-dim factor (column side); output space of dim M; H = Jᵀ H_out J;
per-gradient noise covariance c·H; persistent signal power s_j = SNR_j · v_j (v_j = c h_j the noise variance) in each
layer's eigenbasis of H_ll; metric P = diag(p) in that basis; merged Frobenius rule = per-layer step norm
ν Σ_j v_j p_j² = 1 (norm weight n_j = 1), the learning rate ε carries the scale.

Myopic objective (note eq. (Φ)):  Φ(p) = ε sᵀp − ½ ε² c pᵀ(H∘H)p ,  since tr(HPHP) = pᵀ(H∘H)p for diagonal P.

Families compared at each ε
  numeric  : SLSQP optimum over diagonal p ≥ 0 with the per-layer norm constraints (restarts)
  kkt      : the derived closed form, Proposition 2 (exact cross-layer price r_j), iterated to self-consistency
  coh-flat : Proposition 2 with the cross price replaced by a flat per-layer coherence ω_l h_j (Proposition 3)
  damped   : the parent's family p ∝ 1/(T_j + θ_l), one θ_l per layer optimized (θ_l > −min T)
  own-only : per-factor optimum ignoring the cross-layer price (r_j := 0)
  identity, T^-1 (T_j = v_j + s_j)
Suites: (A) heterogeneous SNR with cross-layer terms; (B) uniform SNR with cross-layer terms; (C) uniform SNR,
cross-layer terms removed (H block diagonal), where the damped family must be exactly optimal.
Then ℓ*(ε) within the family (Proposition 5), the schedule (Proposition 7) and saturating progress (Proposition 6).
usage: OMP_NUM_THREADS=4 python results/optimal_metric/check.py      (about ten minutes on CPU, mostly the schedule
       optimum and the per-layer level search; the closed forms themselves take seconds)
"""
import json
import os

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import erf

rng = np.random.default_rng(0)
NL, D, M, K = 4, 16, 40, 4          # layers, dims per layer, output dims, span size per layer
NU, C = 0.071, 1.0                  # momentum noise reduction ν, noise scale c
SNR0, GAMMA = 3e-3, 0.3             # median per-gradient SNR; SNR ∝ h^γ (span above bulk, as measured)
OUT = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- the synthetic network
h_out = np.exp(rng.uniform(np.log(0.2), np.log(5.0), M))
J0 = rng.normal(size=(M, D)) / np.sqrt(M)                      # shared footprint -> cross-layer overlap
Js = []
for _ in range(NL):
    Jl = (0.85 * J0 + 0.5 * rng.normal(size=(M, D)) / np.sqrt(M)) @ np.diag(np.exp(rng.uniform(-1.2, 1.2, D)))
    _, V = np.linalg.eigh(Jl.T @ (h_out[:, None] * Jl))
    Js.append(Jl @ V)                                           # rotate: H_ll diagonal in the layer's basis
J = np.concatenate(Js, axis=1)
H = J.T @ (h_out[:, None] * J)
N = NL * D
layer = np.repeat(np.arange(NL), D)
h = np.diag(H).copy()
v = C * h
w = NU * v
own = layer[:, None] == layer[None, :]
H2_full = H ** 2
H2_block = H2_full * own
snr_het = SNR0 * (h / np.median(h)) ** GAMMA * np.exp(0.6 * rng.normal(size=N))
snr_uni = np.full(N, SNR0)
LAYERS = [layer == l for l in range(NL)]


def norm_layers(p):
    p = p.copy()
    for i in LAYERS:
        p[i] /= np.sqrt(np.sum(w[i] * p[i] ** 2))
    return p


def tr_solve(num, a, wl):
    """Trust-region step: p = num/(a + 2μ wl) with Σ wl p² = 1 and μ ≥ −min a/(2 wl).
    Hard case (the bound is reached before the norm): put the remaining norm on the argmin direction.
    Returns (p, μ)."""
    f = lambda mu: np.sum(wl * (num / (a + 2 * mu * wl)) ** 2) - 1.0
    j0 = np.argmin(a / wl)
    lo = -a[j0] / (2 * wl[j0])
    hi = 1.0
    while f(hi) > 0:
        hi *= 10
    eps_lo = lo + 1e-12 * max(abs(lo), 1e-300)
    if num[j0] > 0 or f(eps_lo) > 0:
        if f(eps_lo) > 0:
            mu = brentq(f, eps_lo, hi, rtol=1e-14)
            return num / (a + 2 * mu * wl), mu
    # hard case
    mask = np.arange(len(num)) != j0
    p = np.zeros(len(num))
    p[mask] = num[mask] / (a[mask] + 2 * lo * wl[mask])
    rest = 1.0 - np.sum(wl[mask] * p[mask] ** 2)
    p[j0] = np.sqrt(max(rest, 0.0) / wl[j0])
    return p, lo


def mu_solve(num, a, i):
    return tr_solve(num, a, w[i])[1]


class Suite:
    def __init__(self, snr, H2, tag):
        self.snr, self.H2, self.tag = snr, H2, tag
        self.s = snr * v
        self.T = v + self.s

    def phi(self, p, eps):
        return eps * self.s @ p - 0.5 * eps ** 2 * C * p @ self.H2 @ p

    def kkt(self, eps, flat_coherence=False, iters=3000):
        """Prop. 2: p_j = (ε s_j − ε² c r_j)_+ / (ε² c h_j² + 2 μ_l w_j); r_j the cross-layer price.
        flat_coherence: r_j → ω_l h_j with ω_l = Σ_{j∈l} r_j p_j / Σ_{j∈l} h_j p_j (Prop. 3)."""
        p = norm_layers(np.ones(N))
        theta = np.zeros(NL)
        for it in range(iters):
            p_old = p.copy()
            for l, i in enumerate(LAYERS):
                r = self.H2[i][:, ~i] @ p[~i]
                if flat_coherence:
                    r = h[i] * (r @ p[i]) / (h[i] @ p[i])
                num = np.maximum(eps * self.s[i] - eps ** 2 * C * r, 0.0)
                a = eps ** 2 * C * h[i] ** 2
                pn, mu = tr_solve(num, a, w[i])
                p[i] = 0.7 * p[i] + 0.3 * pn
                theta[l] = C * 2 * mu * NU / eps ** 2          # damping in units of T (T ≈ c h)
            p = norm_layers(p)
            if np.max(np.abs(p - p_old)) < 1e-13 * np.max(p):
                break
        return p, theta

    def numeric(self, eps, x_init, restarts=3):
        cons = [{"type": "eq", "fun": (lambda p, i=i: np.sum(w[i] * p[i] ** 2) - 1.0)} for i in LAYERS]
        best = None
        for k in range(restarts):
            x0 = x_init if k == 0 else norm_layers(np.exp(rng.normal(size=N)))
            r = minimize(lambda p: -self.phi(p, eps), x0, jac=lambda p: -(eps * self.s - eps ** 2 * C * self.H2 @ p),
                         constraints=cons, bounds=[(0, None)] * N, method="SLSQP",
                         options={"maxiter": 3000, "ftol": 1e-18})
            if best is None or r.fun < best.fun:
                best = r
        return best.x

    def damped(self, eps):
        """Parent's family p ∝ 1/(T_j + θ_l), coordinate descent on θ_l over (−min T_l, ∞)."""
        th = np.array([np.median(self.T[i]) for i in LAYERS])

        def build(th):
            return norm_layers(np.concatenate([1.0 / (self.T[i] + th[l]) for l, i in enumerate(LAYERS)]))
        for _ in range(30):
            for l, i in enumerate(LAYERS):
                tmin = np.min(self.T[i])

                def f(t):
                    t2 = th.copy(); t2[l] = -tmin + np.exp(t)
                    return -self.phi(build(t2), eps)
                th[l] = -tmin + np.exp(minimize_scalar(f, bounds=(np.log(tmin) - 25, np.log(tmin) + 25),
                                                       method="bounded", options={"xatol": 1e-9}).x)
        return build(th), th

    def own_only(self, eps):
        p = np.zeros(N)
        for i in LAYERS:
            a = eps ** 2 * C * h[i] ** 2
            p[i] = tr_solve(eps * self.s[i], a, w[i])[0]
        return p


def eps0_of(su):
    """ε at which the own-only unconstrained myopic optimum p = s/(ε c h²) has unit norm (θ = 0 boundary)."""
    return np.median([np.sqrt(np.sum(w[i] * (su.s[i] / (C * h[i] ** 2)) ** 2)) for i in LAYERS])


class Lines(list):
    def append(self, x):                        # print each line as produced, so a late failure loses nothing
        super().append(x)
        print(x, flush=True)


lines = Lines()
cost_id = norm_layers(np.ones(N)) @ H2_full @ norm_layers(np.ones(N))
cost_id_own = norm_layers(np.ones(N)) @ H2_block @ norm_layers(np.ones(N))
lines.append(f"setup: {NL} layers x {D} dims, output dim {M}; cross-layer share of tr(HPHP) at the identity metric "
             f"{1 - cost_id_own / cost_id:.3f}; median SNR {SNR0:.1e}")
suites = [Suite(snr_het, H2_full, "A het-SNR, cross"), Suite(snr_uni, H2_full, "B uni-SNR, cross"),
          Suite(snr_uni, H2_block, "C uni-SNR, no cross")]
FAC = (0.02, 0.1, 0.3, 1.0, 3.0)
results = {}
checks = {}
for su in suites:
    e0 = eps0_of(su)
    rows = []
    hi = su.snr >= np.median(su.snr)
    for f in FAC:
        eps = f * e0
        p_k, th_k = su.kkt(eps)
        p_n = su.numeric(eps, p_k)
        p_c, th_c = su.kkt(eps, flat_coherence=True)
        p_d, th_d = su.damped(eps)
        p_o = su.own_only(eps)
        p_i = norm_layers(np.ones(N))
        p_t = norm_layers(1.0 / su.T)
        ph = {k: su.phi(x, eps) for k, x in (("numeric", p_n), ("kkt", p_k), ("coh_flat", p_c), ("damped", p_d),
                                             ("own_only", p_o), ("identity", p_i), ("Tinv", p_t))}
        om_t = (su.H2 @ p_k - np.where(True, h ** 2 * p_k, 0)) / h      # cross price per unit curvature, r_j / h_j
        cv_om = np.mean([np.std(om_t[i]) / np.mean(om_t[i]) for i in LAYERS]) if su.H2 is H2_full else 0.0
        Tm = np.array([np.median(su.T[i]) for i in LAYERS])
        rows.append(dict(f=f, eps=eps, phi=ph, kkt_vs_num=float(np.max(np.abs(p_k - p_n)) / np.max(p_n)),
                         theta_kkt=float(np.median(th_k / Tm)), theta_damped=float(np.median(th_d / Tm)),
                         omega_cv=float(cv_om), eps_omega_over_snr=float(eps * np.mean(om_t) / SNR0),
                         contrast=float(p_k[hi].mean() / p_k[~hi].mean()) if hi.sum() < N else float("nan")))
    results[su.tag] = rows
    lines.append(f"\nSuite {su.tag}.  ε0 = {e0:.3g} (own-only myopic optimum has unit norm at ε0).")
    lines.append("  regret (Φ_numeric − Φ)/|Φ_numeric| (0 = optimal, negative = beats the SLSQP restarts); "
                 "θ in units of the layer's median T; ω̃ cv = spread of the coherence over a layer's directions.")
    lines.append("  ε/ε0  | Φ_num     | kkt-num | kkt      coh-flat damped   own-only identity T^-1    | θ_kkt   θ_damped | ω̃ cv | εω̃/SNR0")
    for r in rows:
        Pn = r["phi"]["numeric"]
        q = {k: (Pn - r["phi"][k]) / abs(Pn) for k in r["phi"]}
        lines.append(f"  {r['f']:5.2f} | {Pn:+.2e} | {r['kkt_vs_num']:.0e} | {q['kkt']:+.1e} {q['coh_flat']:+.4f} {q['damped']:+.4f} "
                     f"{q['own_only']:+.4f} {q['identity']:+.4f} {q['Tinv']:+.4f} | {r['theta_kkt']:+.3g} "
                     f"{r['theta_damped']:+.3g} | {r['omega_cv']:.2f} | {r['eps_omega_over_snr']:.3f}")
    checks[su.tag] = dict(
        # θ > 0: each layer's subproblem is a convex-on-the-ellipsoid trust region and the fixed point is the optimum;
        # θ < 0: the coupled problem is non-convex, and the fixed point need only be stationary (tolerance 1e-3)
        kkt_exact=all((r["phi"]["numeric"] - r["phi"]["kkt"]) / abs(r["phi"]["numeric"])
                      < (1e-6 if r["theta_kkt"] > 0 else 1e-3) for r in rows),
        beats=all(r["phi"]["kkt"] > max(r["phi"]["identity"], r["phi"]["Tinv"]) for r in rows),
        theta_decreasing=all(rows[k + 1]["theta_kkt"] < rows[k]["theta_kkt"] for k in range(len(rows) - 1)))
checks["C"] = dict(damped_exact=all(abs(r["phi"]["damped"] / r["phi"]["numeric"] - 1) < 1e-6
                                    for r in results["C uni-SNR, no cross"]))

# ---------------------------------------------------------------- ℓ*(ε) within the family (suite A)
su = suites[0]
span = np.zeros(N, bool)
for i in LAYERS:
    idx = np.where(i)[0]
    span[idx[np.argsort(su.T[idx])[-K:]]] = True


def fam_p(ells):
    return norm_layers(np.where(span, 1.0 / su.T, 1.0 / np.repeat(ells, D)))


def fam_opt(eps):
    ells = np.array([np.median(su.T[i & ~span]) for i in LAYERS])
    for _ in range(40):
        for l in range(NL):
            def f(t):
                e = ells.copy(); e[l] = np.exp(t)
                return -su.phi(fam_p(e), eps)
            ells[l] = np.exp(minimize_scalar(f, bounds=(np.log(1e-5), np.log(1e5)), method="bounded",
                                             options={"xatol": 1e-11}).x)
    return ells


def ell_exact(p, eps):
    """Prop. 5 (KKT on the two family scales): ℓ* = [Σ_U g/K ÷ Σ_U w/K²] / [Σ_B g ÷ Σ_B w], g = ε s − ε² c (H∘H p)."""
    g = eps * su.s - eps ** 2 * C * su.H2 @ p
    return np.array([(np.sum(g[i & span] / su.T[i & span]) / np.sum(w[i & span] / su.T[i & span] ** 2))
                     / (np.sum(g[i & ~span]) / np.sum(w[i & ~span])) for i in LAYERS])


def ell_explicit(p, eps, theta):
    """Prop. 5 explicit form: ℓ* ≈ K_H (ℓ_B + θ)/(K_H + θ) · (SNR_U − ω̂_U)/(SNR_B − ω̂_B),
    with ω̂ = ε r/h the cross price per unit curvature, SNR_B noise-weighted, ℓ_B the mean bulk T."""
    om = eps * (su.H2 @ p - h ** 2 * p) / h
    out = []
    for l, i in enumerate(LAYERS):
        U, B = i & span, i & ~span
        KH = 1.0 / np.mean(1.0 / su.T[U])
        lB = np.mean(su.T[B])
        sU = np.mean(su.snr[U] - om[U])
        sB = np.sum(v[B] * (su.snr[B] - om[B])) / np.sum(v[B])
        out.append(KH * (lB + theta[l]) / (KH + theta[l]) * sU / sB)
    return np.array(out)


lines.append("\nℓ*(ε) per layer, suite A (span = top-K of T, span gain 1/K_i = 1/T_i, bulk gain 1/ℓ).")
lines.append("  ε/ε0 | layer | ℓ* numeric | Prop.5 exact | Prop.5 explicit | ℓ_B (mean bulk T) | K_H")
e0 = eps0_of(su)
ell_rows = []
for f in FAC:
    eps = f * e0
    e_num = fam_opt(eps)
    pf = fam_p(e_num)
    _, th = su.kkt(eps)
    e_ex, e_xp = ell_exact(pf, eps), ell_explicit(pf, eps, th)
    for l, i in enumerate(LAYERS):
        KH = 1.0 / np.mean(1.0 / su.T[i & span])
        ell_rows.append(dict(f=f, layer=l, num=e_num[l], exact=e_ex[l], explicit=e_xp[l]))
        lines.append(f"  {f:4.2f} | {l} | {e_num[l]:.4g} | {e_ex[l]:.4g} | {e_xp[l]:.4g} | "
                     f"{np.mean(su.T[i & ~span]):.4g} | {KH:.4g}")
# (4) is the interior first-order condition; at the bounds 1e-5 / 1e5 the family optimum is a boundary point
interior = [x for x in ell_rows if 1e-4 < x["num"] < 1e4]
lines.append(f"  interior optima: {len(interior)} of {len(ell_rows)}; the rest sit at the search bounds (boundary optima)")
checks["ell_exact_interior"] = all(abs(x["exact"] / x["num"] - 1) < 1e-3 for x in interior)
# (4') assumes positive damping and positive net bulk benefit; check it where θ > 0 (ε < ε0)
checks["ell_explicit_within_20pct_interior_below_eps0"] = all(abs(x["explicit"] / x["num"] - 1) < 0.2
                                                             for x in interior if x["f"] < 1.0)

# ---------------------------------------------------------------- schedule vs myopic (one layer, own curvature)
# WSD: hold t_w at ε_pk, then linear decay to 0 over t_d. P fixed over the schedule (diagonal, one factor).
d1 = 24
h1 = np.exp(np.linspace(np.log(0.05), np.log(20.0), d1))
snr1 = SNR0 * np.exp(0.5 * rng.normal(size=d1))
s1, w1 = snr1 * C * h1, NU * C * h1
t_w, t_d = 1500, 1500
eps_pk = 0.01
sched = np.concatenate([np.full(t_w, eps_pk), eps_pk * np.linspace(1, 0, t_d + 1)[1:]])
E0 = sched.sum()
T_eff = E0 / eps_pk
rem = np.concatenate([np.cumsum(sched[::-1])[::-1][1:], [0.0]])     # E_t = Σ_{s>t} ε_s


def lfinal_modes(p):
    V = np.zeros(d1)
    for e in sched:
        V = (1 - e * p * h1) ** 2 * V + e ** 2 * p ** 2 * C * h1
    return -E0 * s1 * p + 0.5 * h1 * V


def lfinal(p):
    return lfinal_modes(p).sum()


def lfinal_jac(p, dp=1e-7):                     # modes are separable: one extra pass gives every partial
    return (lfinal_modes(p + dp) - lfinal_modes(p - dp)) / (2 * dp)


def leftover_frac(z):
    """φ(z) of Prop. 7: final energy / hold floor (c λ ε_pk / 4), z = λ ε_pk t_d, continuum limit."""
    z = np.asarray(z, float)
    Iz = np.where(z > 1e-6, np.sqrt(np.pi) * erf(np.sqrt(np.maximum(z, 1e-300))) / (4 * np.maximum(z, 1e-300) ** 1.5)
                  - np.exp(-z) / (2 * np.maximum(z, 1e-300)), 1.0 / 3 - z / 5)
    return np.exp(-z) * (1 - np.exp(-2 * z * t_w / t_d)) + 2 * z * Iz


def psi(z, dz=1e-6):                                                  # d(zφ)/dz
    return ((z + dz) * leftover_frac(z + dz) - np.maximum(z - dz, 0) * leftover_frac(np.maximum(z - dz, 0))) \
        / (z + dz - np.maximum(z - dz, 0))


def nrm1(p):
    return p / np.sqrt(np.sum(w1 * p ** 2))


best = None
for k in range(3):
    x0 = nrm1(np.exp(rng.normal(size=d1)) if k else np.ones(d1))
    rr = minimize(lfinal, x0, jac=lfinal_jac,
                  constraints=[{"type": "eq", "fun": lambda p: np.sum(w1 * p ** 2) - 1.0}],
                  bounds=[(0, None)] * d1, method="SLSQP", options={"maxiter": 3000, "ftol": 1e-16})
    if best is None or rr.fun < best.fun:
        best = rr
p_sched = best.x


def foc_solve(iters=400):
    """Prop. 7: p_j ∝ (SNR_j − ψ(z_j)/(4 T_eff))_+ / n_j, z_j = ε_pk t_d h_j p_j (fixed point, norm by μ)."""
    p = nrm1(np.ones(d1))
    for _ in range(iters):
        z = eps_pk * t_d * h1 * p
        num = np.maximum(E0 * s1 - 0.25 * C * eps_pk * h1 * psi(z), 0)
        p = nrm1(0.7 * p + 0.3 * nrm1(num / w1 + 1e-300))
    return p


def price_solve(weight_fn, iters=300):
    """KKT with injection price c h_j² p_j W_j: p_j = E0 s_j / (c h_j² W_j + 2 μ w_j)."""
    p = nrm1(np.ones(d1))
    for _ in range(iters):
        a = C * h1 ** 2 * weight_fn(p)
        p = nrm1(0.5 * p + 0.5 * tr_solve(E0 * s1, a, w1)[0])
    return p


p_myo = price_solve(lambda p: np.full(d1, np.sum(sched ** 2)))                     # D = 1, no drain
p_foc = foc_solve()
# closed form of the leftover against the exact recursion, per mode at p_sched
V = np.zeros(d1)
for e in sched:
    V = (1 - e * p_sched * h1) ** 2 * V + e ** 2 * p_sched ** 2 * C * h1
E_rec = 0.5 * h1 * V
E_cf = C * p_sched * h1 * eps_pk / 4 * leftover_frac(eps_pk * t_d * h1 * p_sched)
z_s = eps_pk * t_d * h1 * p_sched
ratio = p_sched / p_myo
slow, fast = z_s < 0.3, z_s > 10
L_s, L_m, L_f, L_i = lfinal(p_sched), lfinal(p_myo), lfinal(p_foc), lfinal(nrm1(np.ones(d1)))
L_t = lfinal(nrm1(1.0 / (C * h1 + s1)))
lines.append(f"\nSchedule, one factor: hold {t_w} steps at ε={eps_pk}, linear decay to 0 over {t_d}; P fixed; "
             "L_final relative to start (lower is better).")
lines.append(f"  schedule optimum {L_s:.5e} | Prop.7 rule {L_f:.5e} | myopic price (no drain) {L_m:.5e} | "
             f"identity {L_i:.5e} | T^-1 {L_t:.5e}")
lines.append(f"  closed-form leftover vs recursion: max rel err {np.max(np.abs(E_cf / E_rec - 1)):.3f}")
lines.append(f"  p_sched/p_myopic: slow modes (z<0.3, n={slow.sum()}) "
             f"{(ratio[slow].min() if slow.any() else float('nan')):.3f}-{(ratio[slow].max() if slow.any() else float('nan')):.3f};"
             f" fast modes (z>10, n={fast.sum()}) {ratio[fast].min():.3f}-{ratio[fast].max():.3f}")
lines.append("  per mode (every 3rd): z_j = ε t_d λ_j | p_sched·h_j (contrast profile) | p_sched/p_myopic | p_prop7/p_sched")
for j in range(0, d1, 3):
    lines.append(f"    {z_s[j]:9.3g} | {p_sched[j] * h1[j]:.3g} | {ratio[j]:.3f} | {p_foc[j] / p_sched[j]:.3f}")
checks["schedule"] = dict(prop7_recovers=bool((L_f - L_s) < 0.05 * (L_m - L_s)),
                          fast_depart_more=bool(np.mean(ratio[fast]) > np.mean(ratio[slow]) if slow.any() else True),
                          leftover_closed_form=bool(np.max(np.abs(E_cf / E_rec - 1)) < 0.05))
# ---------------------------------------------------------------- saturating progress (Prop. 6), one factor
# Progress over a horizon of E (in lr units, E = Σ ε) on a consumed-gradient mode saturates:
#   Π(p) = Σ_j (s_j/h_j)(1 − exp(−E h_j p_j)),  norm ν Σ v_j p_j² = 1.  Claim: p_j = W0(β_j)/(E h_j),
#   β_j = SNR_j E² h_j / (2 μ ν n_j), W0 the Lambert function; slope d log p / d log h goes 0 → −1 as E grows.
from scipy.special import lambertw  # noqa: E402

h3 = np.exp(np.linspace(np.log(0.05), np.log(20.0), 24))
v3, w3 = C * h3, NU * C * h3


def sat_prog(p, s3, E):
    return np.sum(s3 / h3 * (1 - np.exp(-E * h3 * p)))


def lambert_solve(s3, E):
    snr3 = s3 / v3

    def p_of(mu):
        beta = snr3 * E ** 2 * h3 / (2 * mu * NU)
        return np.real(lambertw(beta)) / (E * h3)
    f = lambda lm: np.sum(w3 * p_of(np.exp(lm)) ** 2) - 1.0
    lo, hi = -50.0, 50.0
    while f(lo) < 0 and lo > -600:
        lo *= 2
    while f(hi) > 0 and hi < 600:
        hi *= 2
    lm = brentq(f, lo, hi)
    return p_of(np.exp(lm))


lines.append("\nSaturating progress (Prop. 6), one factor, uniform SNR: Lambert-W form vs SLSQP, and the slope "
             "d log p/d log h (0 = identity metric, −1 = inverse curvature).")
lines.append("  λ̄E (median h·p·E) | rel. gap Π_lambert vs Π_numeric | slope d log p/d log h | one-step slope ratio "
             "B/A | window-progress ratio B/A")
s3u = SNR0 * v3
sat_rows = []
for E in (0.03, 0.3, 3.0, 30.0, 300.0):
    pl = lambert_solve(s3u, E)
    best = None
    for k in range(3):
        x0 = (pl if k == 0 else np.exp(rng.normal(size=24)))
        x0 = x0 / np.sqrt(np.sum(w3 * x0 ** 2))
        rr = minimize(lambda p: -sat_prog(p, s3u, E), x0, bounds=[(0, None)] * 24, method="SLSQP",
                      constraints=[{"type": "eq", "fun": lambda p: np.sum(w3 * p ** 2) - 1.0}],
                      options={"maxiter": 3000, "ftol": 1e-16})
        if best is None or rr.fun < best.fun:
            best = rr
    gap = (sat_prog(pl, s3u, E) - (-best.fun)) / abs(best.fun)
    slope = np.polyfit(np.log(h3), np.log(pl), 1)[0]
    # two rules at fixed norm: A = inverse second moment (high contrast), B = identity (low contrast)
    pA = (1 / v3) / np.sqrt(np.sum(w3 / v3 ** 2))
    pB = np.ones(24) / np.sqrt(np.sum(w3))
    r_slope = (s3u @ pB) / (s3u @ pA)
    r_win = sat_prog(pB, s3u, E) / sat_prog(pA, s3u, E)
    lamE = np.median(h3 * pl * E)
    sat_rows.append(dict(E=E, lamE=lamE, gap=gap, slope=slope, r_slope=r_slope, r_win=r_win))
    lines.append(f"  {lamE:9.3g} | {gap:+.1e} | {slope:+.3f} | {r_slope:.3f} | {r_win:.3f}")
checks["saturation"] = dict(lambert_optimal=all(r["gap"] > -1e-6 for r in sat_rows),
                            slope_to_inverse=sat_rows[0]["slope"] > -0.1 and sat_rows[-1]["slope"] < -0.6)

flat = {}
for k, d in checks.items():
    if isinstance(d, dict):
        flat.update({f"{k}:{kk}": bool(vv) for kk, vv in d.items()})
    else:
        flat[k] = bool(d)
ok = all(bool(x) for x in flat.values())
lines.append(f"\nVERDICT {'PASS' if ok else 'FAIL'}: " + "; ".join(f"{k} {bool(x)}" for k, x in flat.items()))
txt = "\n".join(lines)
open(os.path.join(OUT, "check.log"), "w").write(txt + "\n")
json.dump(dict(results=results, ell=ell_rows, checks=flat,
               sched=dict(L_sched=L_s, L_myopic=L_m, L_prop7=L_f, L_identity=L_i, L_Tinv=L_t, z=z_s.tolist(),
                          ratio=ratio.tolist(), p_sched=p_sched.tolist(), p_prop7=p_foc.tolist())),
          open(os.path.join(OUT, "check.json"), "w"), indent=1, default=float)
