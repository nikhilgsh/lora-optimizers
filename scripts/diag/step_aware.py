"""The step-aware objective J_step at finite r/d against its two surrogates, as functions of the level.

Objects (docs/notes/dside_metric_oracle.md, docs/notes/polar_deteq.md): the step is Δ(M; Q̂) = msign(M Q̂^-1/2) Q̂^-1/2,
J_step(Q̂) = E_G[1 - cos_T(Δ(G T^1/2; Q̂), Δ(G T^1/2; T))], a function of the spectrum c of A = T^1/2 Q̂^-1 T^1/2 and of
ρ = r/d only. Evaluated here by the deterministic equivalent `lora_playground.polar_deteq` (J_det).
    J_quad = 1 - mean(c) / rms(c)                 the ρ -> 0 limit (what the replay score J× estimates)
    K      = mean(c - 1 - log c)                  the linear (KL) criterion; K* = log mean(c) - mean(log c) at its best scale
    J_exp1 = 1 - (m1 / sqrt(m2)) [1 + ρ (m3 / (2 m1 m2) - 5 m2 / (8 m1²) + 1/8)]   first order in ρ, m_k = mean(c^k)
J_exp1: with X = G A Gᵀ = tr(A)(I + E_X), Y = G Gᵀ = d (I + E_Y), expand E tr(X^1/2 Y^-1/2) to second order in E (Wishart
second moments) and E||Δ(Q̂)||_T² = tr A - r / τ with τ from Σ τ c / (1 + τ c) = r to second order in r / tr A.

    python scripts/diag/step_aware.py --mode theory --out results/step_aware/theory.json     # CPU: J_det vs Monte Carlo, asymmetry
    python scripts/diag/step_aware.py --mode atoms --out results/step_aware/atoms.json       # CPU: moment-matched reductions
    python scripts/diag/step_aware.py --mode identity --out results/step_aware/identity.json # CPU: resolvent form of J_det
    python scripts/diag/step_aware.py --mode side --side 3.q_proj.B --out results/step_aware/3.q_proj.B.u.json   # GPU
    python scripts/diag/step_aware.py --mode report --out results/step_aware/tables.txt

Side mode (replay conventions of online_linear.py --mode fresh: polon's sketch and every fit on streams 0-2, t mod 6 < 3;
target T / τ + 1e-8 I; coordinates D0 = pooled raw diagonal / τ + 1e-8). The held-out half (t mod 6 >= 3) is split into
six running averages (t mod 12 in HELD). They are far too noisy to give the spectrum of X T directly (the sample
spectrum of their mean is printed for polon's member to show the inflation), so J_step is read from cross-stream moments:
    m_j = tr((X T)^j) / d estimated by tr(X T_a X T_b ...) / d over j DIFFERENT streams, unbiased if the streams are
    independent; widths <= --sample_max_d: m1..m5 as the U-statistic over all cyclic classes; wider: m1..m3, two triples;
    J_quad from (m1, m2); J_exp1 from (m1, m2, m3); J_det2 / J_det3 = J_det of the 2- / 3-atom spectrum with the same
    first 3 / 5 moments (Gauss quadrature of the spectral measure; `--mode atoms` measures their error on full spectra);
    K is linear in T: K = tr(X T̄) / d - log det(X) / d - 1 up to a member-independent constant; K* = its value at the
    member's best scale.
Members X = D^-1/2 (w P + U K^-1 Uᵀ) D^-1/2 at the read-out step; the level curve replaces w by w / mult.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers

SAVE = "/mnt/ceph/users/nghosh/dside_kl_fit/family_floor"
SIDES = ["3.up_proj.B", "3.gate_proj.B", "3.down_proj.A", "3.q_proj.A", "3.q_proj.B", "3.v_proj.B"]
MULTS = [0.1, 0.14, 0.2, 0.28, 0.4, 0.5, 0.63, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5, 3.2, 4.0]


# ------------------------------------------------------------------------------------------------ closed forms
def j_quad_m(m1, m2):
    return 1.0 - m1 / math.sqrt(m2)


def j_exp1_m(m1, m2, m3, rho):
    return 1.0 - (m1 / math.sqrt(m2)) * (1.0 + rho * (m3 / (2.0 * m1 * m2) - 5.0 * m2 / (8.0 * m1 * m1) + 0.125))


def moments(c):
    c = np.asarray(c, dtype=np.float64)
    return float(c.mean()), float((c * c).mean()), float((c ** 3).mean())


def k_star(c):
    c = np.asarray(c, dtype=np.float64)
    return float(np.log(c.mean()) - np.log(c).mean())


def j_det_np(c, r):
    from lora_playground.polar_deteq import polar_deteq_T
    return polar_deteq_T(np.asarray(c, dtype=np.float64), r).J


def mc_direct(c, r, n_draws, seed=0):
    """Monte Carlo of J_step with T = I and Q̂^-1 = diag(c) (exact reduction: J_step depends on the spectrum only).
    W = msign(G C^1/2) C^1/2 is Δ(Q̂) T^1/2, W0 = msign(G) is Δ(T) T^1/2; SVD msign, no use of the trace identities."""
    rng = np.random.default_rng(seed)
    c = np.asarray(c, dtype=np.float64)
    sc = np.sqrt(c)
    cos, num, nq = [], [], []
    for _ in range(n_draws):
        G = rng.standard_normal((r, c.size))
        U, _, Vt = np.linalg.svd(G * sc, full_matrices=False)
        W = (U @ Vt) * sc
        U0, _, V0 = np.linalg.svd(G, full_matrices=False)
        W0 = U0 @ V0
        n_, q_ = float((W * W0).sum()), float((W * W).sum())
        cos.append(n_ / math.sqrt(q_ * r))
        num.append(n_)
        nq.append(q_)
    cos = np.asarray(cos)
    return dict(J=float(1.0 - cos.mean()), se=float(cos.std(ddof=1) / math.sqrt(n_draws)),
                J_ratio=float(1.0 - np.mean(num) / math.sqrt(np.mean(nq) * r)))


def spectra(d):
    i = np.arange(1, d + 1)
    rng = np.random.default_rng(1)
    out = {
        "10% at 0.1": np.where(i <= d // 10, 0.1, 1.0),
        "10% at 10": np.where(i <= d // 10, 10.0, 1.0),
        "50% at 0.25": np.where(i <= d // 2, 0.25, 1.0),
        "lognormal(0.7)": np.exp(0.7 * rng.standard_normal(d)),
        "family: 1/8 at 1, rest 2 i^-0.6": np.where(i <= d // 8, 1.0, 2.0 * np.maximum(i - d // 8, 1) ** -0.6),
    }
    return {k: v.astype(np.float64) for k, v in out.items()}


def theory(a):
    t0 = time.time()
    out = dict(mc=[], asym=[], coef=[], exp=[])
    # ---- A. deterministic equivalent against direct Monte Carlo
    print("## A. J_det against a direct Monte Carlo of the polar step (T-weighted cosine)", flush=True)
    print(f"{'d':>5s} {'r':>4s} {'ρ':>6s}  {'spectrum':34s} {'J_MC ± se':>16s} {'J_MC ratio':>10s} {'J_det':>8s} {'det-MC':>8s} {'J_exp1':>8s} {'J_quad':>8s}", flush=True)
    worst = {}
    cells = [(64, x) for x in (2, 8, 32)] + [(128, x) for x in (4, 16, 64)] + [(256, x) for x in (8, 32, 128)] + [(512, 256), (2048, 256)]
    for d, r in cells:
        draws = {64: 600, 128: 300, 256: 150, 512: 40, 2048: 12}[d]
        for nm, c in spectra(d).items():
            mc = mc_direct(c, r, draws)
            jd = j_det_np(c, r)
            m1, m2, m3 = moments(c)
            rec = dict(d=d, r=r, rho=r / d, spectrum=nm, J_mc=mc["J"], se=mc["se"], J_mc_ratio=mc["J_ratio"], J_det=jd, J_exp1=j_exp1_m(m1, m2, m3, r / d),
                       J_quad=j_quad_m(m1, m2), draws=draws)
            out["mc"].append(rec)
            key = "r>=16" if r >= 16 else "r<16"
            worst[key] = max(worst.get(key, 0.0), abs(jd - mc["J"]))
            print(f"{d:5d} {r:4d} {r / d:6.3f}  {nm:34s} {mc['J']:8.4f} ± {mc['se']:.4f} {mc['J_ratio']:10.4f} {jd:8.4f} {jd - mc['J']:+8.4f} {rec['J_exp1']:8.4f} {rec['J_quad']:8.4f}", flush=True)
    out["mc_worst"] = worst
    ok = worst.get("r>=16", 1.0) <= 0.005
    print(f"max |J_det - J_MC|: r >= 16 {worst.get('r>=16'):.4f}, r < 16 {worst.get('r<16'):.4f} -> DETEQ_CHECK {'PASS' if ok else 'FAIL'} (threshold 0.005 at r >= 16) [{time.time() - t0:.0f}s]", flush=True)
    out["mc_pass"] = bool(ok)
    # ---- B. asymmetry: a fraction f of the spectrum at c, the rest at 1
    d = a.d_theory
    print(f"\n## B. a fraction f of directions at c, the rest at 1 (J_det at d = {d}; K* = log mean c - mean log c)", flush=True)
    cs = [1 / 64, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 2, 4, 8, 16, 64]
    for f in (0.01, 0.1, 0.5):
        nf = max(int(round(f * d)), 1)
        for c in cs:
            spec = np.concatenate([np.full(nf, c), np.ones(d - nf)])
            m1, m2, m3 = moments(spec)
            rec = dict(f=nf / d, c=c, J_quad=j_quad_m(m1, m2), K_star=k_star(spec), J_det={})
            for rho in (0.03, 0.125, 0.5):
                r = max(int(round(rho * d)), 2)
                rec["J_det"][str(rho)] = j_det_np(spec, r)
            out["asym"].append(rec)
            print(f"  f {nf / d:5.3f} c {c:8.4f}  J_quad {rec['J_quad']:.5f}  J_det ρ=.03 {rec['J_det']['0.03']:.5f}  ρ=.125 {rec['J_det']['0.125']:.5f}  ρ=.5 {rec['J_det']['0.5']:.5f}  K* {rec['K_star']:.5f}", flush=True)
    print("  ratio J(c) / J(1/c) (over-weighting c > 1 relative to under-weighting by the same factor):", flush=True)
    by = {(x["f"], x["c"]): x for x in out["asym"]}
    for f in sorted({x["f"] for x in out["asym"]}):
        for c in (2, 4, 8, 16, 64):
            hi, lo = by[(f, c)], by[(f, 1 / c)]
            print(f"  f {f:5.3f} c {c:3d}:  J_quad {hi['J_quad'] / lo['J_quad']:7.3f}  J_det ρ=.03 {hi['J_det']['0.03'] / lo['J_det']['0.03']:7.3f}  ρ=.125 {hi['J_det']['0.125'] / lo['J_det']['0.125']:7.3f}  "
                  f"ρ=.5 {hi['J_det']['0.5'] / lo['J_det']['0.5']:7.3f}  K* {hi['K_star'] / lo['K_star']:7.3f}", flush=True)
    # ---- C. small perturbations c = 1 + ε: J = α v / 2 - β s + ..., v = variance, s = third central moment
    print("\n## C. small perturbations c = 1 + ε: J ≈ α(ρ) v / 2 - β(ρ) s (v variance, s third central moment of c at mean 1)", flush=True)
    print("   J_quad: α = 1, β = 0.  K*: α = 1, β = 1/3.  first order in ρ (derived): α = 1 - 3ρ/4, β = ρ/2", flush=True)
    d = 240
    for rho in (0.025, 0.125, 0.25, 0.5, 0.75):
        r = int(round(rho * d))
        al = []
        for e in (0.04, 0.08):
            spec = np.concatenate([np.full(d // 2, 1 + e), np.full(d // 2, 1 - e)])
            al.append(j_det_np(spec, r) / (e * e / 2))
        alpha = al[0] + (al[0] - al[1]) / 3.0          # Richardson in ε²
        be = []
        for e in (0.04, 0.08):
            nf = d // 6                                 # f = 1/6 at +x, 5/6 at -y, mean zero
            x, y = e * 5.0, e
            sp, sm = np.concatenate([np.full(nf, 1 + x), np.full(d - nf, 1 - y)]), np.concatenate([np.full(nf, 1 - x), np.full(d - nf, 1 + y)])
            s3 = (nf * x ** 3 - (d - nf) * y ** 3) / d
            be.append(-(j_det_np(sp, r) - j_det_np(sm, r)) / (2 * s3))
        beta = be[0] + (be[0] - be[1]) / 3.0
        out["coef"].append(dict(rho=r / d, alpha=alpha, beta=beta, alpha_first=1 - 0.75 * r / d, beta_first=0.5 * r / d))
        print(f"  ρ {r / d:5.3f}: α {alpha:.4f} (first order {1 - 0.75 * r / d:.4f})   β {beta:.4f} (first order {0.5 * r / d:.4f})   β / (α/2) {beta / (alpha / 2):.3f} (K*: 0.667, J_quad: 0)", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"STEP_AWARE_THEORY_OK mc cells {len(out['mc'])} asym {len(out['asym'])} coef {len(out['coef'])} deteq check {'PASS' if ok else 'FAIL'} [{time.time() - t0:.0f}s]", flush=True)
    sys.exit(0 if ok else 4)


def gauss_atoms(m, n):
    """n-point Gauss quadrature of the spectral measure from its moments m = [m1, ..., m_{2n-1}] (m0 = 1): nodes are
    the roots of the monic degree-n orthogonal polynomial, weights from the first n moment equations. Returns
    (nodes, weights) or None when the moments are not those of a positive measure on x > 0 (noisy estimates)."""
    m1 = m[0]
    mu = [1.0] + [m[j] / m1 ** (j + 1) for j in range(2 * n - 1)]           # moments of x / m1
    Hk = np.array([[mu[i + j] for j in range(n)] for i in range(n)])
    rhs = -np.array([mu[i + n] for i in range(n)])
    try:
        co = np.linalg.solve(Hk, rhs)
    except np.linalg.LinAlgError:
        return None
    x = np.roots(np.concatenate([[1.0], co[::-1]]))
    if not np.all(np.isfinite(x)) or np.abs(x.imag).max() > 1e-9 * np.abs(x).max() or x.real.min() <= 0:
        return None
    x = np.sort(x.real)
    try:
        w = np.linalg.solve(np.vander(x, n, increasing=True).T, np.array(mu[:n]))
    except np.linalg.LinAlgError:
        return None
    if w.min() <= 0:
        return None
    return x * m1, w


def _solve_m_w(a, w, rho, t, iters=200):
    f = lambda m: t * m + ((w * a)[None, :] * m[:, None] / (1.0 + a[None, :] * m[:, None])).sum(1) - rho
    lo, hi = np.full_like(t, -80.0), np.full_like(t, 80.0)
    for _ in range(10):
        bad = f(np.exp(lo)) >= 0
        if not bad.any():
            break
        lo = np.where(bad, lo - 80.0, lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        pos = f(np.exp(mid)) > 0
        hi, lo = np.where(pos, mid, hi), np.where(pos, lo, mid)
    m = np.exp(0.5 * (lo + hi))
    assert np.abs(f(m)).max() < 1e-9 * rho, "m fixed point not converged"
    return m


def j_det_w(a, w, rho, step=0.05, umax=70.0):
    """lora_playground.polar_deteq.polar_deteq_T for a spectrum given as atoms a with probability weights w (sum 1)
    and ρ = r/d < 1: the same equations divided by d (t -> t/d, s -> s/d), so real-valued multiplicities are allowed."""
    a, w = np.asarray(a, dtype=np.float64), np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    tau = _solve_m_w(a, w, rho, np.zeros(1))[0]
    norm_q = float((w * a * a * tau / (1.0 + tau * a)).sum())
    u = np.arange(-umax, umax + 0.5 * step, step)
    t, s = float((w * a).sum()) * np.exp(u), np.exp(u)
    mA = _solve_m_w(a, w, rho, t)
    S0 = (w[None, :] / (1.0 + a[None, :] * mA[:, None])).sum(1)
    b = s + 1.0 - rho
    s1 = s * (1.0 + 2.0 * rho / (b + np.sqrt(b * b + 4.0 * s * rho)))
    K = step * (np.sqrt(s)[None, :] / (s1[None, :] + S0[:, None])).sum(1)
    h = (1.0 / (1.0 + a[:, None] * mA[None, :])) @ (step * np.sqrt(t) * mA * K) / np.pi ** 2
    return float(1.0 - (w * a * h).sum() / math.sqrt(norm_q * rho))


def j_det_resolvent(a, w, rho, step=0.05, umax=70.0):
    """J_det written through the single function m(t) (root of t m + mean[a m / (1 + a m)] = ρ), per coordinate:
        P = mean(a) - ρ / τ,  τ = m(0);     N = π^-2 ∫∫ (s t)^-1/2 (ρ - t m(t)) / (s (1 + m_I(s)) + 1 - ρ + t m(t)) ds dt;
        J = 1 - N / sqrt(ρ P).
    Uses Σ_j a_j m / (1 + a_j m) = r - t m and Σ_j 1 / (1 + a_j m) = d - r + t m in polar_deteq's formulas; `identity`
    mode checks it against j_det_w. The spectrum enters only through m(t), t >= 0, and its mean."""
    a, w = np.asarray(a, dtype=np.float64), np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    tau = _solve_m_w(a, w, rho, np.zeros(1))[0]
    P = float((w * a).sum()) - rho / tau
    u = np.arange(-umax, umax + 0.5 * step, step)
    t, s = float((w * a).sum()) * np.exp(u), np.exp(u)
    m = _solve_m_w(a, w, rho, t)
    g = ((w * a)[None, :] * m[:, None] / (1.0 + a[None, :] * m[:, None])).sum(1)     # = ρ - t m(t), summed directly: the
    b = s + 1.0 - rho                                                                # difference cancels to rounding at large t
    s1 = s * (1.0 + 2.0 * rho / (b + np.sqrt(b * b + 4.0 * s * rho)))
    inner = step * (np.sqrt(s)[None, :] / (s1[None, :] + (1.0 - g)[:, None])).sum(1)
    N = float((step * np.sqrt(t) * g * inner).sum()) / np.pi ** 2                    # dt = t du, weight t^-1/2 t = t^1/2
    return 1.0 - N / math.sqrt(rho * P)


def identity(a):
    worst = 0.0
    for nm, c in spectra(256).items():
        for rho in (0.03125, 0.125, 0.5):
            x, y = j_det_w(c, np.ones(c.size), rho), j_det_resolvent(c, np.ones(c.size), rho)
            worst = max(worst, abs(x - y))
            print(f"  ρ {rho:6.3f} {nm:34s} J_det {x:.8f}  resolvent form {y:.8f}", flush=True)
    print(f"STEP_AWARE_IDENTITY_{'OK' if worst < 1e-7 else 'FAIL'} max |diff| {worst:.2e}", flush=True)
    sys.exit(0 if worst < 1e-7 else 4)


def j_atoms(m, n, rho):
    ga = gauss_atoms(m, n)
    return None if ga is None else j_det_w(ga[0], ga[1], rho)


def argmin_log(xs, ys):
    """Minimizer by a parabola through the best grid point and its neighbours in log x; edge flagged."""
    ok = [(x, y) for x, y in zip(xs, ys) if y is not None and y == y]
    if len(ok) < 3:
        return None
    i = min(range(len(ok)), key=lambda j: ok[j][1])
    if i in (0, len(ok) - 1):
        return dict(mult=ok[i][0], value=ok[i][1], edge=True)
    (x0, y0), (x1, y1), (x2, y2) = [(math.log(x), y) for x, y in ok[i - 1:i + 2]]
    dn = (x0 - x1) * (x0 - x2) * (x1 - x2)
    A_ = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / dn
    B_ = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / dn
    xs_ = -B_ / (2 * A_) if A_ > 0 else x1
    return dict(mult=math.exp(xs_), value=y1 - A_ * (x1 - xs_) ** 2 if A_ > 0 else y1, edge=False)


def atoms_check(a):
    """(1) j_det_w against polar_deteq_T; (2) how well the moment-matched 2- and 3-atom spectra and J_exp1 reproduce
    J_det of a full spectrum, and the level that minimizes it, on a synthetic family spectrum (k = 256 directions
    retained at c = 1, complement eigenvalues λ_j with mean 1, complement c = λ_j / mult; KL level = mult 1)."""
    t0 = time.time()
    d = 512
    out = dict(rows=[], levels=[])
    spec = spectra(d)["lognormal(0.7)"]
    e = abs(j_det_w(spec, np.ones(d) / d, 0.125) - j_det_np(spec, 64))
    print(f"## weighted deterministic equivalent vs polar_deteq_T (lognormal, d 512, r 64): |diff| {e:.2e}", flush=True)
    assert e < 1e-8
    print("## J_det of the full spectrum against its moment-matched reductions", flush=True)
    print(f"   {'ρ':>6s} {'spectrum':34s} {'J_det':>8s} {'3-atom':>8s} {'2-atom':>8s} {'J_exp1':>8s} {'J_quad':>8s}", flush=True)
    fm = lambda v: "       -" if v is None else f"{v:8.4f}"
    for rho in (0.03125, 0.125, 0.5):
        for nm, c in spectra(d).items():
            mo = [float((c ** j).mean()) for j in range(1, 6)]
            rec = dict(rho=rho, spectrum=nm, J_det=j_det_w(c, np.ones(d) / d, rho), J_det3=j_atoms(mo, 3, rho), J_det2=j_atoms(mo, 2, rho),
                       J_exp1=j_exp1_m(mo[0], mo[1], mo[2], rho), J_quad=j_quad_m(mo[0], mo[1]))
            out["rows"].append(rec)
            print(f"   {rho:6.3f} {nm:34s} {rec['J_det']:8.4f} {fm(rec['J_det3'])} {fm(rec['J_det2'])} {rec['J_exp1']:8.4f} {rec['J_quad']:8.4f}", flush=True)
    print("## optimal level multiplier (KL level = 1) on the synthetic family, k = 256 retained at c = 1", flush=True)
    print(f"   {'d':>5s} {'ρ':>6s} {'complement':14s} {'S2n/S1²':>8s} | {'J_quad':>7s} {'J_det':>7s} {'3-atom':>7s} {'2-atom':>7s} {'J_exp1':>7s} {'K':>5s} | J_det at: its opt, J_quad opt, KL level", flush=True)
    mults = [0.5, 0.63, 0.8, 0.9, 1.0, 1.12, 1.25, 1.4, 1.6, 1.8, 2.0, 2.5, 3.2, 4.0, 5.0, 6.3, 8.0, 10.0, 13.0, 16.0]
    k = 256
    for dd in (8192, 2048, 512):
        rho = k / dd
        n = dd - k
        j = np.arange(1, n + 1)
        rng = np.random.default_rng(2)
        comps = {"power j^-0.5": j ** -0.5, "power j^-1": j ** -1.0, "lognormal(1)": np.exp(rng.standard_normal(n))}
        for cn, lam in comps.items():
            lam = lam / lam.mean()
            # atoms: thin the complement to 400 quantile atoms (the weighted equivalent takes real multiplicities)
            q = np.sort(lam)
            idx = np.array_split(np.arange(n), min(400, n))
            la, lw = np.array([q[i].mean() for i in idx]), np.array([len(i) / dd for i in idx])
            cur = dict(J_det=[], J_det3=[], J_det2=[], J_exp1=[], J_quad=[])
            for mu in mults:
                aa, ww = np.concatenate([[1.0], la / mu]), np.concatenate([[k / dd], lw])
                mo = [float((ww * aa ** p).sum()) for p in range(1, 6)]
                cur["J_det"].append(j_det_w(aa, ww, rho))
                cur["J_det3"].append(j_atoms(mo, 3, rho))
                cur["J_det2"].append(j_atoms(mo, 2, rho))
                cur["J_exp1"].append(j_exp1_m(mo[0], mo[1], mo[2], rho))
                cur["J_quad"].append(j_quad_m(mo[0], mo[1]))
            am = {key: argmin_log(mults, v) for key, v in cur.items()}
            kap = float((lw * la ** 2).sum() / lw.sum())
            g = lambda key: "      -" if am[key] is None else f"{am[key]['mult']:7.3f}"
            jd = lambda mu: j_det_w(np.concatenate([[1.0], la / mu]), np.concatenate([[k / dd], lw]), rho)
            trio = (jd(am["J_det"]["mult"]), jd(kap), jd(1.0))
            out["levels"].append(dict(d=dd, rho=rho, complement=cn, kappa=kap, argmin={key: v for key, v in am.items()}, J_det_at=dict(own=trio[0], quad=trio[1], kl=trio[2])))
            print(f"   {dd:5d} {rho:6.3f} {cn:14s} {kap:8.3f} | {g('J_quad')} {g('J_det')} {g('J_det3')} {g('J_det2')} {g('J_exp1')}   1.0 | {trio[0]:.4f} {trio[1]:.4f} {trio[2]:.4f}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"STEP_AWARE_ATOMS_OK rows {len(out['rows'])} levels {len(out['levels'])} [{time.time() - t0:.0f}s]", flush=True)


# ------------------------------------------------------------------------------------------------ real sides
HELD = (3, 4, 5, 9, 10, 11)      # t mod 12: the held-out half (t mod 6 >= 3) split into six streams


def side(a):
    import torch
    from dmm_derived import NS, ROWS, Sketch
    from dmm_replay import due
    from lora_playground import metric_conditions as mc
    from lora_playground.polar_deteq import polar_deteq_T_torch
    from lora_playground.warm_sketch import probe_columns
    from online_linear import adf_step, member, VARIANTS
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows or ROWS, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, rb, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    p_, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    r = a.r
    rho = r / d
    b = cb ** NS
    step = a.step
    kmax = 5 if d <= a.sample_max_d else 3                    # highest cross-stream moment
    starts = tuple(range(6)) if d <= a.sample_max_d else (0, 3)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    sk = Sketch(d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 2), dev, U0, G0, "top")
    T = [torch.zeros(d, d, device=dev) for _ in range(3)]
    Hs = {j: torch.zeros(d, d, device=dev) for j in HELD}
    F = torch.zeros(d, d, device=dev)
    wsum, n_fresh, last_fit, basis, trk = 0.0, 0, None, None, None
    for t in range(1, step + 1):
        Z = rows[t - 1].float() / math.sqrt(rb)
        s = t % NS
        if s < 3:
            T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
            sk.observe(Z, t, cb)
            if basis is not None:
                be = cb ** (t - last_fit)
                F.mul_(be).addmm_(Z.T, Z, alpha=1.0 - be)
                wsum = be * wsum + 1.0 - be
                n_fresh += 1
            if trk is not None:
                adf_step(trk, Z, cb ** (t - last_fit), *VARIANTS["adfd_noD"])
            last_fit = t
        else:
            Hs[t % 12].mul_(b * b).addmm_(Z.T, Z, alpha=1.0 - b * b)
        if due(t, every, warm) and sk.seen:
            sk.refresh(raws[t - 1], t)
            if t >= a.start:
                basis = dict(U=sk.U.clone(), K=sk.K.clone(), step=t)
                F.zero_()
                wsum, n_fresh = 0.0, 0
        if t == a.start:   # the per-update tracker (rule (6) of dside_metric_coherent.md = online_linear's adfd_noD), from polon's state
            Tb = sum(T) / 3
            tau0 = Tb.diagonal().amax()
            trk = dict(D=(tau0 * (Tb.diagonal() / tau0 + a.delta) / (1.0 - cb ** t)).clone(), U=sk.U.clone(), M=torch.diag(sk.K.double()), ell=1.0, n=0, step_sq=0.0)
            last_fit = max(u for u in range(1, t + 1) if u % NS < 3)
            del Tb
    del rows, raws
    assert basis is not None, "no refresh at or after --start before --step"
    Tb = sum(T) / 3
    tau = Tb.diagonal().amax()
    Dp = (Tb.diagonal() / tau + a.delta).double()

    def held(Tm):
        M = mc.sym(Tm / tau).double()
        M.diagonal().add_(a.delta)
        return M

    H = [held(Hs[j]) for j in HELD]
    del Hs
    R0 = held(Tb)
    deb = 1.0 - cb ** step
    Cf = mc.sym(F / max(wsum, 1e-30) * deb / tau).double()
    Cf.diagonal().add_(a.delta)
    T01 = [held(T[0]), held(T[1])]
    del T, F, Tb
    eyek = torch.eye(k, dtype=torch.float64, device=dev)
    print(f"# {a.side} d {d} k {k} r {r} ρ {rho:.4f} step {step} basis of step {basis['step']} fresh updates {n_fresh} moments to m{kmax} starts {len(starts)} replay {time.time() - t0:.0f}s", flush=True)

    def wh(Cm, D):
        g = D.rsqrt()
        return Cm * g.unsqueeze(1) * g.unsqueeze(0)

    def kl_scalars(Cw, Ud):
        CU = Cw @ Ud
        K = (Ud * CU).sum(0).clamp_min(1e-10)
        return K, ((Cw.diagonal().sum() - K.sum()) / (d - k)).item()

    cache = {}

    def whitened(D):
        if cache.get("D") is not D:
            cache.clear()
            cache["D"], cache["C"] = D, [wh(Hx, D) for Hx in H]
        return cache["C"]

    def read(D, w, U, W):
        """Read-outs of X = D^-1/2 (w I + U W Uᵀ) D^-1/2 from the six held-out streams (fp64). m_j = tr((X T)^j)/d is
        estimated by products of j DIFFERENT streams (unbiased when the streams are independent), averaged over cyclic
        starts."""
        Ud, Wd = U.double(), W.double()
        WU = Wd @ Ud.T
        Y = [w * Ch + (Ch @ Ud) @ WU for Ch in whitened(D)]          # C_i X in whitened coordinates
        mo = [sum(y.diagonal().sum() for y in Y).item() / (6 * d)] + [0.0] * (kmax - 1)
        if kmax >= 5:
            # U-statistic: every cyclic class of j distinct streams once (sequences that start with their smallest index)
            acc, cnt = [0.0] * (kmax + 1), [0] * (kmax + 1)

            def walk(P, used, first, depth):
                for c_ in range(first + 1, 6):
                    if c_ in used:
                        continue
                    acc[depth + 1] += (P * Y[c_].T).sum().item()
                    cnt[depth + 1] += 1
                    if depth + 1 < kmax:
                        walk(P @ Y[c_], used | {c_}, first, depth + 1)

            for a_ in range(6):
                walk(Y[a_], {a_}, a_, 1)
            for j in range(1, kmax):
                mo[j] = acc[j + 1] / (cnt[j + 1] * d)
        else:
            for st in starts:
                P = Y[st]
                mo[1] += (P * Y[(st + 1) % 6].T).sum().item() / (len(starts) * d)
                for j in range(2, kmax):
                    P = P @ Y[(st + j - 1) % 6]
                    mo[j] += (P * Y[(st + j) % 6].T).sum().item() / (len(starts) * d)
            del P
        del Y
        ld = (-D.log().sum() + d * math.log(w) + torch.linalg.slogdet(eyek + Wd @ (Ud.T @ Ud) / w)[1]).item()
        out = dict(m=mo, K=mo[0] - ld / d - 1.0, K_star=math.log(mo[0]) - ld / d, scale=mo[0])
        ok = mo[1] > 0 and mo[0] > 0
        out["J_quad"] = j_quad_m(mo[0], mo[1]) if ok else None
        out["J_exp1"] = j_exp1_m(mo[0], mo[1], mo[2], rho) if ok else None
        out["J_det2"] = j_atoms(mo, 2, rho) if ok else None
        out["J_det3"] = j_atoms(mo, 3, rho) if ok and kmax >= 5 else None
        return out

    def read_sample(D, w, U, W):
        """Sample spectrum of X^1/2 T̄ X^1/2, T̄ the mean of the six held-out streams (noise-inflated; shown for the size
        of the inflation only)."""
        Ud, Wd = U.double(), W.double()
        Q, Rq = torch.linalg.qr(Ud)
        ev, Ve = torch.linalg.eigh(mc.sym(Rq @ Wd @ Rq.T))
        Qv = Q @ Ve
        sq = math.sqrt(w)
        Ch = sum(whitened(D)) / 6
        half = lambda Mx: sq * Mx + (Mx @ Qv) @ (((w + ev).clamp_min(1e-300).sqrt() - sq).unsqueeze(1) * Qv.T)
        c = torch.linalg.eigvalsh(mc.sym(half(half(Ch).T))).clamp_min(1e-14)
        m1, m2 = c.mean().item(), c.square().mean().item()
        return dict(J_det=polar_deteq_T_torch(c, r).item(), J_quad=j_quad_m(m1, m2), kappa=m2 / m1 ** 2)

    # ---- members
    U, Kp = basis["U"], basis["K"].double()
    Ud = U.double()
    Kin, ell_in = kl_scalars(wh(R0, Dp), Ud)
    Kf, ell_f = kl_scalars(wh(Cf, Dp), Ud)
    del R0, Cf
    # quadratic-fitted level on polon's member from the fit streams' cross statistic (0 | 1): argmax of lin / sqrt(quad)
    Pw = lambda Ch: Ch - (Ch @ Ud) @ Ud.T
    Rw = lambda Ch: (Ch @ Ud) @ ((1.0 / Kp).unsqueeze(1) * Ud.T)
    C0, C1 = wh(T01[0], Dp), wh(T01[1], Dp)
    P0, P1, Q0, Q1 = Pw(C0), Pw(C1), Rw(C0), Rw(C1)
    a1, b1 = 0.5 * (P0.diagonal().sum() + P1.diagonal().sum()).item(), 0.5 * (Q0.diagonal().sum() + Q1.diagonal().sum()).item()
    a2, a12, b2 = (P0 * P1.T).sum().item(), 0.5 * ((P0 * Q1.T).sum() + (Q0 * P1.T).sum()).item(), (Q0 * Q1.T).sum().item()
    del C0, C1, P0, P1, Q0, Q1, T01
    den = a2 * b1 - a12 * a1
    wq = (b2 * a1 - a12 * b1) / den if den > 0 else float("nan")
    ell_q = 1.0 / wq if wq > 0 else float("nan")
    mem = {"polon": (Dp, 1.0, U, torch.diag(1.0 / Kp - 1.0))}
    if ell_q == ell_q:
        mem["quad_level"] = (Dp, 1.0 / ell_q, U, torch.diag(1.0 / Kp - 1.0 / ell_q))
    mem["fresh_kl_level"] = (Dp, 1.0 / ell_f, U, torch.diag(1.0 / Kp - 1.0 / ell_f))
    mem["fresh_kl"] = (Dp, 1.0 / ell_f, U, torch.diag(1.0 / Kf - 1.0 / ell_f))
    mem["insample_kl_level"] = (Dp, 1.0 / ell_in, U, torch.diag(1.0 / Kp - 1.0 / ell_in))
    mem["insample_kl"] = (Dp, 1.0 / ell_in, U, torch.diag(1.0 / Kin - 1.0 / ell_in))
    if trk is not None:
        Dt, wt, Ut, Wt = member(trk)
        mem["tracker"] = ((Dt.double() * deb / tau.item()), wt, Ut, Wt)      # the tracker's D is on the debiased raw scale
    fp = os.path.join(a.save_dir, f"{a.side}_step{step}_p3.pt")
    if os.path.exists(fp):
        saved = torch.load(fp, map_location=dev, weights_only=False)
        sc = saved["tau"] / tau.item()
        for nm in ("alg", "F1"):
            q = saved[nm]
            mem[{"alg": "one_direction", "F1": "F1"}[nm]] = (q["D"].double() * sc, q["w"], q["U"], torch.diag(1.0 / q["K"].double() - q["w"]))
        q = saved["F0"]
        G = q["G"].double()
        mem["F0"] = (saved["D0"].double() * sc / q["a"].double().exp(), 1.0, G, -torch.linalg.inv(eyek + G.T @ G))
        del saved
    out = dict(side=a.side, d=d, k=k, r=r, rho=rho, step=step, basis_step=basis["step"], n_fresh=n_fresh, kmax=kmax, mults=MULTS, members={}, curves={},
               levels=dict(polon=1.0, quad_level=ell_q, fresh_kl=ell_f, insample_kl=ell_in, tracker=None if trk is None else trk["ell"]))
    print("## members (cross-stream moments of the six held-out streams; F1 / F0 / one_direction were fitted with streams 0-3, so half of the held-out rows are in-sample for them)", flush=True)
    print(f"   {'member':18s} {'level':>7s} | {'J_quad':>7s} {'J_exp1':>7s} {'J_det2':>7s} {'J_det3':>7s} | {'K*':>8s} {'K':>8s} {'scale':>6s} | {'m2/m1²':>6s} {'m3/m1³':>6s}", flush=True)
    fm = lambda v, w_=7: " " * (w_ - 1) + "-" if v is None or v != v else f"{v:{w_}.4f}"
    for nm, m in mem.items():
        rec = read(*m)
        rec["level"] = 1.0 / m[1]
        if nm == "polon":
            rec["sample"] = read_sample(*m)
        out["members"][nm] = rec
        mo = rec["m"]
        print(f"   {nm:18s} {fm(rec['level'])} | {fm(rec['J_quad'])} {fm(rec['J_exp1'])} {fm(rec['J_det2'])} {fm(rec['J_det3'])} | {rec['K_star']:8.4f} {rec['K']:8.4f} {rec['scale']:6.3f} | "
              f"{mo[1] / mo[0] ** 2:6.3f} {mo[2] / mo[0] ** 3:6.3f}", flush=True)
        json.dump(out, open(a.out, "w"), indent=1)
    sm = out["members"]["polon"]["sample"]
    print(f"   polon, sample spectrum of the six-stream mean (noise-inflated): m2/m1² {sm['kappa']:.3f}  J_quad {sm['J_quad']:.4f}  J_det {sm['J_det']:.4f} [members {time.time() - t0:.0f}s]", flush=True)

    # ---- level curves: w -> w / mult on a family member (U orthonormal), everything else fixed
    def scaled(m, mult):
        D, w, U_, W = m
        return D, w / mult, U_, W + (w - w / mult) * eyek

    keys = ("J_quad", "J_exp1", "J_det2", "J_det3", "K", "K_star")
    curve_members = [nm for nm in ("polon", "fresh_kl", "insample_kl", "tracker", "one_direction", "F1") if nm in mem]
    for nm in curve_members:
        base = mem[nm]
        cur = dict(mult=MULTS, level=[(1.0 / base[1]) * mu for mu in MULTS], **{key: [] for key in keys})
        for mu in MULTS:
            rec = read(*scaled(base, mu))
            for key in keys:
                cur[key].append(rec[key])
        cur["argmin"] = {key: argmin_log(MULTS, cur[key]) for key in keys}
        out["curves"][nm] = cur
        print(f"## level curve on {nm} (its level {1.0 / base[1]:.4f}; mult scales the level) [{time.time() - t0:.0f}s]", flush=True)
        print("   mult    " + " ".join(f"{mu:7.2f}" for mu in MULTS), flush=True)
        for key in keys:
            if all(v is None for v in cur[key]):
                continue
            am = cur["argmin"][key]
            tail = "" if am is None else f"  | argmin mult {am['mult']:.3f}{' (edge)' if am['edge'] else ''} = level {am['mult'] / base[1]:.4f}"
            print(f"   {key:7s} " + " ".join(fm(v) for v in cur[key]) + tail, flush=True)
        json.dump(out, open(a.out, "w"), indent=1)
    out["wall_s"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)
    n_curves = len(out["curves"])
    print(f"STEP_AWARE_SIDE_OK {a.side} members {len(out['members'])} curves {n_curves} of {len(curve_members)} wall {out['wall_s']:.0f}s", flush=True)
    sys.exit(0 if n_curves == len(curve_members) and n_curves > 0 else 3)


def report(a):
    """Markdown tables from the per-side JSON files (*.u.json preferred: the full U-statistic)."""
    base = os.path.dirname(os.path.abspath(a.out))
    res = {}
    for s in SIDES:
        for fn in (f"{s}.u.json", f"{s}.json"):
            if os.path.exists(os.path.join(base, fn)):
                res[s] = json.load(open(os.path.join(base, fn)))
                break
    fm = lambda v, p=3: "-" if v is None or v != v else f"{v:.{p}f}"

    def step_key(cur):
        """J_det3 where the 3-atom reduction exists on the whole grid, else J_det2."""
        return "J_det3" if all(v is not None for v in cur["J_det3"]) else "J_det2"

    def at(cur, key, mult):
        xs, ys = [math.log(x) for x in cur["mult"]], cur[key]
        return None if any(y is None for y in ys) or mult is None else float(np.interp(math.log(min(max(mult, cur["mult"][0]), cur["mult"][-1])), xs, ys))

    L = []
    L.append("Table A. Level that minimizes each objective on polon's member (level 1 = polon; everything else fixed), and the levels the replay's rules deploy.\n")
    L.append("| side | d | r/d | J_quad | J_step | J_exp1 | K | K* | fresh KL | in-sample KL | tracker | J_step read |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s, o in res.items():
        cur = o["curves"]["polon"]
        sk_ = step_key(cur)
        am = cur["argmin"]
        g = lambda key: "-" if am.get(key) is None else (fm(am[key]["mult"]) + ("*" if am[key]["edge"] else ""))
        lv = o["levels"]
        L.append(f"| {s} | {o['d']} | {o['rho']:.3f} | {g('J_quad')} | {g(sk_)} | {g('J_exp1')} | {g('K')} | {g('K_star')} | {fm(lv['fresh_kl'])} | {fm(lv['insample_kl'])} | {fm(lv['tracker'])} | {sk_} |")
    L.append("\nTable B. J_step on polon's member as a function of the level multiplier, minus its value at polon's level (×1000; negative = better than polon).\n")
    ms = [0.1, 0.2, 0.4, 0.63, 1.0, 1.6, 2.5, 4.0]
    for key_name in ("J_step", "J_quad", "K_star"):
        L.append(f"| {key_name} | " + " | ".join(f"{m:g}" for m in ms) + " |")
        L.append("|---|" + "---|" * len(ms))
        for s, o in res.items():
            cur = o["curves"]["polon"]
            key = step_key(cur) if key_name == "J_step" else key_name
            ref = cur[key][cur["mult"].index(1.0)]
            L.append(f"| {s} | " + " | ".join(f"{1000 * (cur[key][cur['mult'].index(m)] - ref):+.1f}" for m in ms) + " |")
        L.append("")
    L.append("Table C. Members at the read-out step: J_step / J_quad / K* (K* differences are per coordinate; lower is better in every column).\n")
    names = ["polon", "quad_level", "fresh_kl_level", "fresh_kl", "insample_kl_level", "insample_kl", "tracker", "one_direction", "F1", "F0"]
    L.append("| side | " + " | ".join(names) + " |")
    L.append("|---|" + "---|" * len(names))
    for s, o in res.items():
        allv = all(o["members"].get(nm, {}).get("J_det3") is not None for nm in names if nm in o["members"])
        key = "J_det3" if allv else "J_det2"
        ref = o["members"]["polon"]["K_star"]
        L.append(f"| {s} | " + " | ".join("-" if nm not in o["members"] else f"{fm(o['members'][nm][key])} / {fm(o['members'][nm]['J_quad'])} / {o['members'][nm]['K_star'] - ref:+.3f}" for nm in names) + " |")
    L.append("\nTable D. J_step on polon's member at the levels of interest (value at the level, by log-linear interpolation of the curve).\n")
    L.append("| side | polon (1) | J_quad optimum | fresh KL level | in-sample KL level | K optimum | J_step optimum | spread polon − best |")
    L.append("|---|---|---|---|---|---|---|---|")
    for s, o in res.items():
        cur = o["curves"]["polon"]
        key = step_key(cur)
        am, lv = cur["argmin"], o["levels"]
        pts = [1.0, am["J_quad"]["mult"], lv["fresh_kl"], lv["insample_kl"], am["K"]["mult"], am[key]["mult"]]
        vals = [at(cur, key, p) for p in pts]
        L.append(f"| {s} | " + " | ".join(fm(v, 4) for v in vals) + f" | {fm(vals[0] - min(vals), 4)} |")
    txt = "\n".join(L)
    open(a.out, "w").write(txt + "\n")
    print(txt)
    print(f"STEP_AWARE_REPORT_OK sides {len(res)} of {len(SIDES)}")
    sys.exit(0 if len(res) == len(SIDES) else 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="side", choices=("theory", "atoms", "side", "report", "identity"))
    ap.add_argument("--side")
    ap.add_argument("--rows", default=None)
    ap.add_argument("--step", type=int, default=250)
    ap.add_argument("--start", type=int, default=64)
    ap.add_argument("--r", type=int, default=256, help="rank of the polar step (the adapter rank)")
    ap.add_argument("--delta", type=float, default=1e-8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_dir", default=SAVE)
    ap.add_argument("--sample_max_d", type=int, default=2048, help="above this width: moments to m3 from two cyclic starts (else m5 from six)")
    ap.add_argument("--d_theory", type=int, default=400)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.mode == "theory":
        return theory(a)
    if a.mode == "atoms":
        return atoms_check(a)
    if a.mode == "report":
        return report(a)
    if a.mode == "identity":
        return identity(a)
    return side(a)


if __name__ == "__main__":
    main()
