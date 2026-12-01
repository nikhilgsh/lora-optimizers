"""Parameter-free damping from the slow/stiff boundary (CPU, about a minute).

Rule. Shape y_j = a/(τ_j + θ) in units of T, normalized by Σ_j ν τ_j y_j² = 1 (merged-Frobenius step norm per side,
learning rate carried by the side's step norm s_p(t)). The direction at τ = θ has per-row curvature κ_θ = θ/c_T and
gain y_θ = a/(2θ), so its relaxation over the run is z_θ = 2 κ_θ y_θ S = a S / c_T, S = Σ_t s_p(t). Setting z_θ = z₀:

    ν Σ_j τ_j/(τ_j + θ)² = (S / (z₀ c_T))²                                                    (B)

with c_T = r/N_tok (Fisher identity, independent tokens; r the rank, N_tok tokens per step). Default z₀ = 1;
the optimum's value at the boundary is z₀ = z(1; Z), Z = 1.5 T σ̄ (rot.z_of_u), ≈ W₀(Z) for Z ≫ 1.
p = 1 closed form: θ = (z₀ c_T/S) √(ν Λ(d/k*) tr T / H_d(1)),  Λ(X) = ln(1+X) - X/(1+X),  k* = τ₁/θ.

Checks (no constant fitted): the toy optimum (toy.py), the derived per-side θ (rule R1) at 8 states, the full law (11)
with the same Fisher curvature, and the window drift estimate.
"""
import math
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import lambertw

import nm
import rot

N_TOK = 4 * 4 * 2048          # batch_size 4 x grad_accum 4 x seq 2048 (packed): tokens per optimizer step
T_RUN = 9000
GAMMA = 0.5772156649


def theta_B(tau, S, cT, z0):
    """Root of (B) on a spectrum (NaN if over budget: ν Σ 1/τ < (S/(z₀ c_T))²)."""
    tt = tau[tau > 0].astype(np.float64)
    rhs = (S / (z0 * cT)) ** 2
    lhs = lambda th: nm.NU * float((tt / (tt + th) ** 2).sum())
    if lhs(0.0) <= rhs:
        return float("nan")
    return math.exp(brentq(lambda lt: math.log(lhs(math.exp(lt)) / rhs), math.log(tt.min() * 1e-10),
                           math.log(tt.max() * 1e10)))


def theta_B_p1(trace, d, S, cT, z0):
    """p = 1 closed form, iterated on Λ(d/k*), k* = τ₁/θ, τ₁ = tr T/H_d(1)."""
    t1 = trace / rot.H(1.0, d)
    amp = z0 * cT / S
    th = amp * math.sqrt(nm.NU * t1 * math.log(d))
    for _ in range(30):
        X = d * th / t1
        th = amp * math.sqrt(nm.NU * t1 * max(math.log1p(X) - X / (1 + X), 1e-12))
    return th


def z0_opt(sig, T):
    """Optimum's relaxation at the boundary u = 1, and its Lambert approximation W₀(Z)."""
    Z = 1.5 * T * sig
    return float(rot.z_of_u(np.array([1.0]), Z)[0]), float(np.real(lambertw(Z))), Z


def toy_check():
    import toy
    print("== toy (toy.py configs): damped inverse at θ_B against the exact optimum, exact momentum loss")
    for c in (30.0, 300.0):
        cfg = toy.config("x", c=c)
        r = toy.run(cfg)
        h, n, s2, T = cfg["h"], cfg["n"], cfg["s2"], cfg["T"]
        S = T / 2.0
        sig = 0.05 * nm.NU
        eps = 1 - np.arange(T) / T
        x0 = np.sqrt(s2) / h
        base = r["losses"]["opt_mom"][0]
        zo, zw, Z = z0_opt(sig, T)
        out = []
        for name, z0 in (("z0=1", 1.0), (f"z0=z(1;Z)={zo:.2f}", zo)):
            thT = theta_B(n, S, c, z0)
            y = toy.normalize(1 / (n + thT), n)
            L = nm.loss_mom_exact(eps[:, None] * y[None], h, n, x0).sum()
            out.append(f"{name}: θ_B {thT:.2e} (opt θ*·c {r['theta_star'] * c:.2e}) excess {(L - base) / base:+.1%}")
        print(f"   c={c:5.0f}, Z={Z:.1f}: " + ";  ".join(out) + f";  damped inverse at θ*: "
              f"{(r['losses']['dinv(θ*)'][0] - base) / base:+.1%}")


def main():
    toy_check()
    print("\n== z₀ against σ̄ (T = 9000): optimum z(1;Z), Lambert W₀(Z)")
    for sig in (1e-5, 1e-4, 3e-4, 5e-4, 1e-3, 1e-2, 1e-1):
        zo, zw, Z = z0_opt(sig, T_RUN)
        print(f"   σ̄={sig:.0e}  Z={Z:8.2f}  z(1;Z)={zo:.3f}  W0(Z)={zw:.3f}")

    C = np.load("rot_cache.npz")
    sides = sorted({k.rsplit("|", 1)[0] for k in C.files})
    print(f"\n== per state, medians over sides [q90/q10]; c_T = r/N_tok = {256 / N_TOK:.2e}; S = s_p T/(2η) (whole run)")
    print("   ratios are θ_B / θ_derived; f_B, k*_B at z₀ = 1; over = share of sides with no root of (B) at z₀ = 1;"
          " c_T(A3)/c_T(Fisher) the A3 calibration against the Fisher value")
    res = {}
    for st in rot.STATES:
        R = {k: [] for k in ("r1", "rp1", "rw3", "rw5", "f", "k", "th", "cA3", "rfull", "over")}
        for sd in [s for s in sides if s.startswith(st + "|")]:
            tau = C[sd + "|tau"]
            nb, pool, d, trace, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]
            d = int(d)
            spec = np.append(tau, np.full(d - len(tau), max(nb, 0.0)))
            cT = r / N_TOK
            S = s_p * T_RUN / (2 * eta)
            th1 = theta_B(spec, S, cT, 1.0)
            R["over"].append(not np.isfinite(th1))
            R["r1"].append(th1 / th_d)
            R["rp1"].append(theta_B_p1(trace, d, S, cT, 1.0) / th_d)
            for sig, key in ((3e-4, "rw3"), (5e-4, "rw5")):
                R[key].append(theta_B(spec, S, cT, z0_opt(sig, T_RUN)[0]) / th_d)
            if np.isfinite(th1):
                R["f"].append(float(tau[tau > th1].sum() / trace))
                R["k"].append(int((tau > th1).sum()))
            R["th"].append(th1)
            R["cA3"].append(r * c_eff / cT)
            if sd.endswith("|A") and int(sd.split("|")[1]) % 4 == 0:      # full law (11) on a subsample
                p, tau1 = rot.fit_p(tau, d)
                Z = 1.5 * T_RUN * 4e-4
                kf = rot.k_full(tau1, p, d, cT / (2 * S), Z)
                kb = tau1 / theta_B(spec, S, cT, z0_opt(4e-4, T_RUN)[0])
                R["rfull"].append((tau1 * kf ** -p) / (tau1 * kb ** -p) if np.isfinite(kf) else float("nan"))
        res[st] = R
        g = lambda k: rot.q(R[k])
        print(f"   {st:11s} θ_B/θ_d: z0=1 {g('r1')[0]:.2f} [{g('r1')[1]:.1f}]  p=1 closed {g('rp1')[0]:.2f}  "
              f"σ̄=3e-4 {g('rw3')[0]:.2f}  σ̄=5e-4 {g('rw5')[0]:.2f}   f_B {g('f')[0]:.2f}  k*_B {g('k')[0]:.0f}  "
              f"over {np.mean(R['over']):.2f}  c_T(A3)/c_T(F) {g('cA3')[0]:.3f}  full law/θ_B(σ̄=4e-4) "
              f"{g('rfull')[0]:.2f} [{g('rfull')[1]:.1f}] (n={np.isfinite(R['rfull']).sum()})")
    print("\n== constancy over the run (cand): median θ_B(z₀=1) per state, and median per-side ratio to s2000")
    base = res["s2000_cand"]["th"]
    for st in ("s2000_cand", "s4500_cand", "s7500_cand", "s8500_cand"):
        th = np.array(res[st]["th"])
        print(f"   {st}: median θ_B {np.nanmedian(th):.2e}   per-side ratio to s2000 {np.nanmedian(th / np.array(base)):.2f}")
    print("\nBOUNDARY_OK")


if __name__ == "__main__":
    sys.exit(main())
