"""Floor-only prediction of the damping penalty: ΔL_floor(t) = (Σ_i e_{z_i}(t) restricted to the quasi-static limit)
= c_f(t) · ZF · Δτ / N_tok, with c_f(t) = lim_{z→∞} e_z(t)/z from the same EMA-Nesterov recursion as
bulk_spread/m3fit.py e_grid, and τ = tr of the deflated bulk M (cross-fit moments, m3_s4500_<metric>.json).
Compared with the measured eval-loss trajectory of the theta_sweep arms minus polon_seed1/ref.
# SPLIT: n/a, reads moments measured elsewhere and training logs; selects nothing
"""
import json, re, os
import numpy as np
R = "/mnt/home/nghosh/lora/results"
T, B = 9000, 0.9
eta = 1 - np.arange(T) / T
TS = (1000, 2000, 3000, 4500, 6000, 7000, 8000, 9000)

def e_grid(z):  # verbatim recursion of bulk_spread/m3fit.py e_grid
    z = np.asarray(z, float); S1 = eta.sum(); b = B; b2 = b * b
    Cxx = np.zeros_like(z); Cxm = np.zeros_like(z); Cmm = np.zeros_like(z); res = {}
    for t in range(T):
        q = z * eta[t] / (2 * S1)
        a_, bm, bx, c_ = 1 - q * (1 - b2), -q * b2, -q * (1 - b2), (1 - b)
        Cxx, Cxm, Cmm = (a_ * a_ * Cxx + 2 * a_ * bm * Cxm + bm * bm * Cmm + bx * bx,
                         a_ * c_ * Cxx + (a_ * b + bm * c_) * Cxm + bm * b * Cmm + bx * (1 - b),
                         c_ * c_ * Cxx + 2 * c_ * b * Cxm + b * b * Cmm + (1 - b) ** 2)
        if t + 1 in TS:
            res[t + 1] = 0.5 * Cxx
    return res

zs = np.array([1e3, 3e3, 1e4])
E = e_grid(zs)
print("e_z(t)/(z eta_t) at large z (floor constant; should be ~flat in z):")
for t in TS:
    if t < T:
        print(f"  t={t}: " + " ".join(f"{E[t][i] / (zs[i] * eta[t - 1]):.3e}" for i in range(len(zs))))
cf = {t: E[t][1] / zs[1] for t in TS}   # e_z(t)/z at z = 3e3 (contains the eta_t dependence)

def tau(m):
    d = json.load(open(f"{R}/theta_ladder_xf/m3_s4500_{m}.json"))
    return np.mean([p["tau_D"] for p in d["m3"]]), d["zfac"], d["ntok_step"]

def ev(p):
    out = {}
    for line in open(p):
        if '"event": "eval"' in line:
            s = re.search(r'"step": (\d+)', line); l = re.search(r'"eval_loss": ([0-9.]+)', line)
            if s and l: out[int(s.group(1))] = float(l.group(1))
    return out

t0, ZF, N = tau("th0.0001")
ref = ev(f"{R}/polon_seed1/ref.out")
for m, f in (("raw30", "raw_th3e-3"), ("raw3", "raw_th3e-4"), ("wht30", "wh_th3e-3"), ("wht3", "wh_th3e-4")):
    tm, _, _ = tau(m); meas = ev(f"{R}/theta_sweep/{f}.out")
    print(f"{m}: Δτ/τ_polon = {(tm - t0) / t0:+.4f}")
    print("   step   floor-pred(1e-3)  measured(1e-3)")
    for t in TS:
        pred = cf[t] * ZF * (tm - t0) / N
        print(f"   {t:5d}  {pred * 1e3:+8.2f}         {(meas[t] - ref[t]) * 1e3:+8.2f}")
