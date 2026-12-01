"""Mean-field boundary damping θ(s_p, schedule, d, tr T, N_tok) and its optional spectral refinements (CPU, seconds).

Default (flat spectrum, every τ_j = tr T/d, in (B) of boundary.py with z₀ = 1):
    θ_MF = (c_T / S) √(ν tr T) − tr T / d,    c_T = r/N_tok,  S = Σ_t s_p(t) = s_p(t) Σ_t' η(t')/η(t)
Refinements, no new constant:
    p1     the p = 1 power-law form (boundary.theta_B_p1): same inputs (tr T, d)
    pfit   the power-law form with the side's fitted exponent p and τ₁ (rot.k_slow with a = c_T/S)
    exact  (B) on the measured spectrum (sketch plus bulk)
Each is compared per side with the derived (myopic) θ and with polon's floor δ max q (δ = 1e-4).
"""
import math
import sys

import numpy as np

import boundary as bd
import nm
import rot

N_TOK = bd.N_TOK
T_RUN = bd.T_RUN


def theta_mf(trace, d, S, cT, z0=1.0):
    """Flat spectrum (every τ = tr T/d): exact root of (B); negative means no root."""
    return z0 * cT / S * math.sqrt(nm.NU * trace) - trace / d


def theta_0(trace, d, S, cT, z0=1.0):
    """Default: p = 1 spectrum with Λ(d/k*) set to 1, θ₀ = (z₀ c_T/S) √(ν tr T/(ln d + γ))."""
    return z0 * cT / S * math.sqrt(nm.NU * trace / (math.log(d) + bd.GAMMA))


def theta_p1(trace, d, S, cT):
    """p = 1 fixed point; NaN where it collapses to θ → 0 (no root: ν d²/(2τ₁) < (S/c_T)²)."""
    t1 = trace / rot.H(1.0, d)
    if nm.NU * d * d / (2 * t1) <= (S / cT) ** 2:
        return float("nan")
    return bd.theta_B_p1(trace, d, S, cT, 1.0)


def main():
    C = np.load("rot_cache.npz")
    D = np.load("diagmax_cache.npz")
    dmax = dict(zip(D["keys"].tolist(), D["vals"].tolist()))
    sides = sorted({k.rsplit("|", 1)[0] for k in C.files})
    print("medians over sides [q90/q10 of the per-side ratio]; ratios to the derived θ (myopic R1), then to polon's floor"
          " 1e-4·max diag T; k* = number of eigenvalues above θ; c_T = r/N_tok, N_tok = %d" % N_TOK)
    rows = []
    for st in rot.STATES:
        R = {m: {"rd": [], "rf": [], "k": [], "rx": []} for m in ("θ0", "flat", "p1", "pfit", "exact")}
        Rmy = {"rf": [], "k": []}
        for sd in [s for s in sides if s.startswith(st + "|")]:
            tau = C[sd + "|tau"]
            nb, pool, d, trace, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]
            d = int(d)
            spec = np.append(tau, np.full(d - len(tau), max(nb, 0.0)))
            cT, S = r / N_TOK, s_p * T_RUN / (2 * eta)
            floor = 1e-4 * dmax[sd]
            p, tau1 = rot.fit_p(tau, d)
            kp = rot.k_slow(tau1, p, d, cT / S)
            th = {"θ0": theta_0(trace, d, S, cT), "flat": theta_mf(trace, d, S, cT), "p1": theta_p1(trace, d, S, cT),
                  "pfit": tau1 * kp ** -p, "exact": bd.theta_B(spec, S, cT, 1.0)}
            for m, v in th.items():
                ok = np.isfinite(v) and v > 0
                R[m]["rx"].append(v / th["exact"] if ok and np.isfinite(th["exact"]) else np.nan)
                R[m]["rd"].append(v / th_d if ok else np.nan)
                R[m]["rf"].append(v / floor if ok else np.nan)
                R[m]["k"].append((int((spec > v).sum()), d) if ok else (np.nan, d))
            Rmy["rf"].append(th_d / floor)
            Rmy["k"].append((int((spec > th_d).sum()), d))
        line = []
        for m in ("θ0", "flat", "p1", "pfit", "exact"):
            a, b, x = rot.q(R[m]["rd"]), rot.q(R[m]["rf"]), rot.q(R[m]["rx"])
            k = {dd: np.nanmedian([x for x, y in R[m]["k"] if y == dd]) for dd in (512, 2048, 8192)}
            line.append(f"{m:5s}: /θ_d {a[0]:.2f} [{a[1]:.0f}]  /floor {b[0]:.0f}  /exact {x[0]:.2f} [{x[1]:.1f}]  k*(512/2048/8192) "
                        f"{k[512]:.0f}/{k[2048]:.0f}/{k[8192]:.0f}  no-root {np.mean(np.isnan(R[m]['rd'])):.2f}")
        km = {dd: np.nanmedian([x for x, y in Rmy["k"] if y == dd]) for dd in (512, 2048, 8192)}
        print(f"\n{st}:  derived θ_d /floor {rot.q(Rmy['rf'])[0]:.0f}  k*(512/2048/8192) "
              f"{km[512]:.0f}/{km[2048]:.0f}/{km[8192]:.0f}")
        for x in line:
            print("   " + x)
    print("\nindex reference 0.75√d: " + "/".join(f"{0.75 * math.sqrt(d):.0f}" for d in (512, 2048, 8192)))
    print("\nMF_OK")


if __name__ == "__main__":
    sys.exit(main())
