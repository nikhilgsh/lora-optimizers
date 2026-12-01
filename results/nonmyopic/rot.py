"""Rule of thumb for the damping θ on a power-law spectrum, checked against the toy optimum and the derived per-side θ.

Model per side: T eigenvalues τ_j = τ₁ j^{-p} (j = 1..d), noise n_j = τ_j, curvature κ_j = τ_j / c_T (A3; c_T = r c),
uniform signal-to-noise ratio σ̄, gains normalized by Σ_j ν τ_j y_j² = 1. Write θ (T units) = τ₁ k*^{-p}, u_j = τ_j/θ.
Two gain laws, each turned into one equation for k* by the continuum sum Σ_j g(u_j) = k* ∫₀^{d/k*} g((x)^{-p}) dx:
    slow (damped inverse, Corollary 2):  y_j = a/(τ_j + θ)           ⇒  θ = ν a² k* I(p, d/k*)
        I(p, X) := ∫₀^X x^p/(1+x^p)² dx,    a = σ̄ c_T S/c₁
    stiff (Lambert, Corollary 3):         y_j = c_T W₀(Z u_j)/(2Sτ_j) ⇒  θ = ν (c_T/2S)² k* J(p, Z, d/k*)
        J(p, Z, X) := ∫₀^X x^p W₀(Z x^{-p})² dx,  Z := 2S²σ̄/c₁ = 1.5 T σ̄ on a linear decay
J → Z² I as Z → 0, so the stiff law contains the slow law with θ ≫ τ. Trace fraction above θ: f = H_{k*}(p)/H_d(p),
H_k(p) = Σ_{j≤k} j^{-p}.

The derived per-side θ (rule R1 of metric_score_full, the myopic window rule) is the slow law with
a = σ_pool c_T/(G0 s_p) on the measured spectrum. Units: S = Σ_t s_p(t) and c₁ = Σ_t s_p(t)², with s_p(t) the side's
step norm, so S/c₁ = 1.5 η/s_p and c_T/(2S) = c_T η/(s_p T) at a state with lr fraction η, for a run of T steps.

Usage:  python rot.py extract   (reads the fx_*.pt files once, writes rot_cache.npz; about 25 s)
        python rot.py           (analysis, seconds)
"""
import math
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import lambertw

import nm

FX = "/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3/results/metric_score_full/fx_{}.pt"
STATES = ["s2000_cand", "s2000_l1", "s4500_cand", "s4500_l1", "s7500_cand", "s7500_l1", "s8500_cand", "s8500_l1"]
G0 = 0.7710921075451224          # window_noise.G(0, 40): the window factor in rule R1's amplitude
T_RUN = 9000


def extract():
    import torch
    out = {}
    for st in STATES:
        d = torch.load(FX.format(st), map_location="cpu", weights_only=False)
        raw, info, eta = d["side_stats"]["raw"], d["meta"]["rule_info"]["R1p"], d["meta"]["eta"]
        for key, s in raw.items():
            tag = f"{st}|{key[0]}|{key[1]}"
            n, s2 = s["n"].double().numpy(), s["s2"].double().numpy()
            nb, s2b, dd = float(s["n_bulk"]), float(s["s2_bulk"]), s["d"]
            mult = dd - len(n)
            pool = (s2.sum() + mult * s2b) / (n.sum() + mult * nb)
            out[tag + "|tau"] = s["tau"].float().numpy()
            out[tag + "|sc"] = np.array([nb, pool, dd, s["trace"], s["s_p"], s["r"], s["c_eff"],
                                         info[key]["theta_raw"], eta])
    np.savez_compressed("rot_cache.npz", **out)
    print(f"extracted {len(out) // 2} sides")


def _grid(p, X, n=6001):
    lx = math.log(X)
    u = np.linspace(min(lx, 0.0) - 30.0 / (p + 1), lx, n)
    return u, np.exp(u)


def I_int(p, X):
    """∫₀^X x^p/(1+x^p)² dx on a log grid, plus the analytic piece x0^{p+1}/(p+1) below the grid."""
    u, x = _grid(p, X)
    v = x ** p
    return float(np.trapezoid(x * v / (1 + v) ** 2, u)) + x[0] ** (p + 1) / (p + 1)


def J_int(p, Z, X):
    """∫₀^X x^p W₀(Z x^{-p})² dx on a log grid (the integrand is ~ x^p ln² x near 0)."""
    u, x = _grid(p, X)
    w = np.real(lambertw(Z * x ** -p))
    return float(np.trapezoid(x * x ** p * w ** 2, u))


_ZTAB = {}


def z_of_u(u, Z):
    """Universal per-direction optimum z(u; Z) = argmin_z e^{-z} + z²(φ(z) + 1/u)/(2Z), u = τ/θ (the exact continuum
    KKT of Proposition 1 in these units). Tabulated per Z on a log grid of u and interpolated in log u."""
    if Z not in _ZTAB:
        lu = np.linspace(-25, 25, 2001)
        zg = np.concatenate([[0.0], np.logspace(-9, math.log10(60.0), 3000)])
        ph = nm.phi(np.maximum(zg, 1e-300))
        obj = np.exp(-zg)[None, :] + zg[None, :] ** 2 * (ph[None, :] + np.exp(-lu)[:, None]) / (2 * Z)
        _ZTAB[Z] = (lu, zg[obj.argmin(1)])
    lu, zt = _ZTAB[Z]
    return np.interp(np.log(u), lu, zt)


def K_int(p, Z, X):
    """∫₀^X x^p z(x^{-p}; Z)² dx on a log grid (exact-continuum counterpart of Z² I and J)."""
    u, x = _grid(p, X)
    zz = z_of_u(np.maximum(x ** -p, 1e-300), Z)
    return float(np.trapezoid(x * x ** p * zz ** 2, u))


def H(p, k):
    k = int(max(1, min(k, 10 ** 7)))
    return float((np.arange(1, k + 1, dtype=np.float64) ** -p).sum())


def k_star(tau1, p, d, rhs):
    """Root in log k of τ₁ k^{-p} = k · rhs(d/k)."""
    g = lambda lk: math.log(tau1) - p * lk - lk - math.log(rhs(d / math.exp(lk)))
    try:
        return math.exp(brentq(g, math.log(1e-6), math.log(1e9)))
    except ValueError:
        return float("nan")


def k_slow(tau1, p, d, a):
    return k_star(tau1, p, d, lambda X: nm.NU * a * a * I_int(p, X))


def k_stiff(tau1, p, d, cT_over_2S, Z):
    return k_star(tau1, p, d, lambda X: nm.NU * cT_over_2S ** 2 * J_int(p, Z, X))


def k_full(tau1, p, d, cT_over_2S, Z):
    return k_star(tau1, p, d, lambda X: nm.NU * cT_over_2S ** 2 * K_int(p, Z, X))


def budget_head(tau, cT_over_2S, Z):
    """Norm used when θ → 0⁺ (every direction at its head optimum z(∞; Z)): < 1 means over budget (θ < 0)."""
    zh = float(z_of_u(np.array([1e10]), Z)[0])
    tt = tau[tau > 0].astype(np.float64)
    return nm.NU * (cT_over_2S * zh) ** 2 * float((1 / tt).sum())


def theta_exact(tau, a):
    """θ from the measured spectrum: Σ ν a² τ/(τ+θ)² = 1 (complement included as copies of its mean)."""
    tt = tau[tau > 0].astype(np.float64)
    nrm = lambda th: nm.NU * a * a * float((tt / (tt + th) ** 2).sum())
    if nrm(0.0) < 1:
        return float("nan")
    return math.exp(brentq(lambda lt: math.log(nrm(math.exp(lt))), math.log(tt.min() * 1e-8),
                           math.log(tt.max() * 1e8)))


def fit_p(tau, d):
    j = np.arange(1, len(tau) + 1)
    m = (j >= 3) & (j <= d // 4) & (tau > 0)
    A = np.vstack([np.ones(m.sum()), np.log(j[m])]).T
    c0, c1 = np.linalg.lstsq(A, np.log(tau[m].astype(np.float64)), rcond=None)[0]
    return -c1, math.exp(c0)


def q(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(np.median(x)), float(np.percentile(x, 90) / np.percentile(x, 10))


def toy_check():
    """The two laws against the toy's exact optimum (toy.py: d = 200, p = 1.2, τ₁ = 1, ε0 = 1, T = 2000)."""
    import toy
    print("== toy: rule against the exact optimum of toy.py, θ in T units (θ_T = c θ)")
    for c in (30.0, 300.0):
        cfg = toy.config("x", c=c)
        r = toy.run(cfg)
        sig, T = 0.05 * nm.NU, cfg["T"]
        S, c1 = T / 2, T / 3
        th_slow = k_slow(1.0, 1.2, 200, sig * c * S / c1) ** -1.2
        Z = 2 * S * S * sig / c1
        k = k_stiff(1.0, 1.2, 200, c / (2 * S), Z)
        kf = k_full(1.0, 1.2, 200, c / (2 * S), Z)
        print(f"   c={c:5.0f} (Z {Z:.1f}): slow law {th_slow:.3e} vs toy θ_slow·c {r['theta_slow'] * c:.3e};  "
              f"Lambert law {k ** -1.2:.3e}, full law {kf ** -1.2:.3e} vs toy θ*·c {r['theta_star'] * c:.3e}; "
              f"k* {kf:.0f}, f {H(1.2, kf) / H(1.2, 200):.2f}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        return extract()
    toy_check()
    C = np.load("rot_cache.npz")
    sides = sorted({k.rsplit("|", 1)[0] for k in C.files})
    print("\n== derived θ (rule R1, myopic) on the measured spectra; medians over sides, [q90/q10]")
    print("   p fitted on 3 <= j <= d/4. Ratios: θ_rule/θ_derived. 'exact sum': slow law on the measured τ;"
          " 'power law': slow law, fitted (τ₁, p); 'p=1.2': τ₁ = tr T/H_d(1.2)")
    rows = {}
    for st in STATES:
        recs = []
        for sd in [s for s in sides if s.startswith(st + "|")]:
            tau = C[sd + "|tau"]
            nb, pool, d, trace, s_p, r, c, th_d, eta = C[sd + "|sc"]
            d = int(d)
            cT = r * c
            a_d = max(pool, 1e-6) * cT / (G0 * s_p)
            p, tau1 = fit_p(tau, d)
            th_ex = theta_exact(np.append(tau, np.full(d - len(tau), max(nb, 0.0))), a_d)
            kp = k_slow(tau1, p, d, a_d)
            t12 = trace / H(1.2, d)
            k12 = k_slow(t12, 1.2, d, a_d)
            # p = 1 closed form: θ = a √(ν τ₁ L), τ₁ = tr T / H_d(1), L = ln(1+X) - X/(1+X), X = d/k*, k* = τ₁/θ
            t1c = trace / H(1.0, d)
            th1 = a_d * math.sqrt(nm.NU * t1c * (math.log(d) - 1))
            for _ in range(20):
                X = d * th1 / t1c
                th1 = a_d * math.sqrt(nm.NU * t1c * max(math.log1p(X) - X / (1 + X), 1e-12))
            recs.append(dict(r_p1=th1 / th_d, g_meas=th_d / math.sqrt(trace) * s_p,
                             g_pred=th1 / math.sqrt(trace) * s_p,
                             p=p, tau1=tau1, d=d, cT=cT, s_p=s_p, eta=eta, trace=trace, pool=pool, th_d=th_d,
                             r_ex=th_ex / th_d, r_pl=tau1 * kp ** -p / th_d, r_12=t12 * k12 ** -1.2 / th_d,
                             f_d=float(tau[tau > th_d].sum() / trace), f_pl=H(p, kp) / H(p, d),
                             k_d=int((tau > th_d).sum()), k_pl=kp, tau=tau))
        rows[st] = recs
        g = lambda k: q([x[k] for x in recs])
        print(f"   {st:11s} p {g('p')[0]:.2f} [{g('p')[1]:.2f}]  σ_pool {g('pool')[0]:.1e}  f derived {g('f_d')[0]:.2f} "
              f"rule {g('f_pl')[0]:.2f}  k* derived {g('k_d')[0]:.0f} rule {g('k_pl')[0]:.0f}  ratio: exact sum "
              f"{g('r_ex')[0]:.2f}  power law {g('r_pl')[0]:.2f} [{g('r_pl')[1]:.1f}]  p=1.2 {g('r_12')[0]:.2f} "
              f"[{g('r_12')[1]:.1f}]  p=1 closed {g('r_p1')[0]:.2f} [{g('r_p1')[1]:.1f}]  θ·s_p/√trT meas {g('g_meas')[0]:.2e} "
              f"[{g('g_meas')[1]:.1f}]")

    print("\n== non-myopic θ (full law, fixed shape over a T = 9000-step run) against the derived θ; medians over sides")
    print("   c_T/(2S) = c_T η/(s_p T), Z = 1.5 T σ̄. 'over' = share of sides over budget (θ ≤ 0: even the head optimum")
    print("   z(∞;Z) on every direction leaves step norm unused). σ̄* = the σ̄ at which the full law equals the derived θ")
    for st in STATES:
        parts = []
        for sig in (3e-4, 5e-4):
            Z = 1.5 * T_RUN * sig
            rr, ff, over = [], [], 0
            for x in rows[st]:
                g2 = x["cT"] * x["eta"] / (x["s_p"] * T_RUN)
                if budget_head(x["tau"], g2, Z) < 1:
                    over += 1
                    continue
                kf = k_full(x["tau1"], x["p"], x["d"], g2, Z)
                rr.append(x["tau1"] * kf ** -x["p"] / x["th_d"])
                ff.append(H(x["p"], kf) / H(x["p"], x["d"]))
            parts.append(f"σ̄={sig:.0e}: θ/θ_d {np.nanmedian(rr) if rr else float('nan'):.2g} f {np.nanmedian(ff) if ff else float('nan'):.2f} "
                         f"over {over / len(rows[st]):.2f}")
        # σ̄* per side by bisection in log σ̄ (slow + stiff via the full law), on a subsample for speed
        sub = rows[st][::7]
        sstar = []
        for x in sub:
            g2 = x["cT"] * x["eta"] / (x["s_p"] * T_RUN)
            def gap(ls):
                Z = 1.5 * T_RUN * math.exp(ls)
                if budget_head(x["tau"], g2, Z) < 1:
                    return -50.0
                kf = k_full(x["tau1"], x["p"], x["d"], g2, Z)
                return math.log(x["tau1"] * kf ** -x["p"] / x["th_d"]) if np.isfinite(kf) else -50.0
            try:
                sstar.append(math.exp(brentq(gap, math.log(1e-5), math.log(0.3), xtol=0.02)))
            except ValueError:
                pass
        ss = q(sstar) if sstar else (float("nan"), float("nan"))
        print(f"   {st:11s} " + "  ".join(parts) + f"  σ̄* {ss[0]:.1e} [{ss[1]:.1f}] (n={len(sstar)})  σ_pool {q([x['pool'] for x in rows[st]])[0]:.1e}")

    print("\n== over-budget diagnostic at σ̄ = 4e-4, s4500_cand: median head budget ν (c_T z_h/2S)² Σ 1/τ"
          " (over budget if < 1)")
    Z = 1.5 * T_RUN * 4e-4
    zh = float(z_of_u(np.array([1e10]), Z)[0])
    b_all, b_cut, b_pl = [], [], []
    for x in rows["s4500_cand"]:
        g2 = x["cT"] * x["eta"] / (x["s_p"] * T_RUN)
        t = np.sort(x["tau"][x["tau"] > 0])[::-1]
        b_all.append(budget_head(t, g2, Z))
        b_cut.append(budget_head(t[: int(0.9 * len(t))], g2, Z))
        j = np.arange(1, x["d"] + 1)
        b_pl.append(budget_head(x["tau1"] * j ** -x["p"], g2, Z))
    print(f"   z_h(Z={Z:.1f}) = {zh:.2f};  measured spectrum {np.median(b_all):.2e};  bottom 10% dropped "
          f"{np.median(b_cut):.2e};  fitted power law {np.median(b_pl):.2e};  head-relaxation gain c_T η/(s_p T) "
          f"median {np.median([x['cT'] * x['eta'] / (x['s_p'] * T_RUN) for x in rows['s4500_cand']]):.2e}")

    print("\n== elasticities d ln θ / d ln x of the slow law with the derived amplitude, median side of s4500_cand")
    xs = sorted(rows["s4500_cand"], key=lambda x: x["th_d"])
    x = xs[len(xs) // 2]
    a0 = max(x["pool"], 1e-6) * x["cT"] / (G0 * x["s_p"])
    th = lambda t1, p, d, a: t1 * k_slow(t1, p, d, a) ** -p
    base = th(x["tau1"], x["p"], x["d"], a0)
    for name, args in (("a (σ, c_T, 1/s_p)", (x["tau1"], x["p"], x["d"], a0 * 1.1)),
                       ("τ₁ (tr T at fixed p)", (x["tau1"] * 1.1, x["p"], x["d"], a0)),
                       ("d", (x["tau1"], x["p"], int(x["d"] * 1.1), a0))):
        print(f"   {name:22s} {math.log(th(*args) / base) / math.log(1.1):+.2f}")
    tr = x["tau1"] * H(x["p"], x["d"])
    for dp in (-0.2, 0.2):
        p2 = x["p"] + dp
        t1 = tr / H(p2, x["d"])
        k2 = k_slow(t1, p2, x["d"], a0)
        print(f"   p {dp:+.1f} at fixed tr T: θ ×{t1 * k2 ** -p2 / base:.2f}, f {H(p2, k2) / H(p2, x['d']):.2f}")
    print(f"   (median side: p {x['p']:.2f}, d {x['d']}, k* {k_slow(x['tau1'], x['p'], x['d'], a0):.0f})")
    print("\n== fitted p by side dimension d (s4500_cand): " + "  ".join(
        f"d={dd}: {np.median([x['p'] for x in rows['s4500_cand'] if x['d'] == dd]):.2f}" for dd in (512, 2048, 8192)))

    print("\n== f = H_k*(p)/H_d(p) for d = 2048:")
    for p in (1.0, 1.2, 1.4):
        print(f"   p={p}: " + "  ".join(f"k*={k}: {H(p, k) / H(p, 2048):.2f}" for k in (10, 30, 100, 300, 1000)))
    print("\nROT_OK")


if __name__ == "__main__":
    sys.exit(main())
