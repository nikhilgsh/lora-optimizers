"""theta_fam with the L2 signal model replaced (theta_derivation.md (P7)): g(z) = (1-pi) e^-z - pi z + z^2 phi(z)/(2Z),
g'(z) = -(1-pi) e^-z - pi + z psi(z)/Z, minimized over the damped-inverse family exactly as fam.theta_fam (400-point
scan + Brent), on the same inputs as results/theta_derivation/chi.py (rot_cache spectra, N_tok 23456, T 9000,
K = 2 chi S/(c_T sqrt nu)). Every second side.
usage: python fam_pers.py <state> <sigma_meas>"""
import math
import sys

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")      # bootstrap: NM's phi/psi, not a package
sys.path.insert(0, "/mnt/home/nghosh/lora/results/theta_derivation")
import fam  # noqa: E402
import nm  # noqa: E402

C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
NTOK, T = 23456, 9000
st, sig_meas = sys.argv[1], float(sys.argv[2])


def g_pi(z, Z, pi):
    return (1 - pi) * np.exp(-z) - pi * z + z ** 2 * nm.phi(z) / (2 * Z)


def theta_pi(tau, K, Z, pi):
    def Fr(lt):
        th = math.exp(lt)
        w = tau / (tau + th)
        zeta = K / math.sqrt(float((tau / (tau + th) ** 2).sum()))
        return float(g_pi(zeta * w, Z, pi).sum())
    xs = np.linspace(math.log(tau.min() * 1e-6), math.log(tau.max() * 1e6), 400)
    v = [Fr(x) for x in xs]
    i = int(np.argmin(v))
    if i == 0:
        return 0.0
    if i == len(xs) - 1:
        return float("inf")
    return math.exp(minimize_scalar(Fr, bracket=(xs[i - 1], xs[i], xs[i + 1]), tol=1e-10).x)


cases = [("base Init pi=0, sig=4e-4", 0.0, 4e-4), ("pi=1, sig=4e-4 (model switch only)", 1.0, 4e-4),
         (f"pi=1, sig={sig_meas:.1e} (measured const)", 1.0, sig_meas),
         (f"pi=0, sig={sig_meas:.1e} (scale only)", 0.0, sig_meas)]
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith(st + "|")})[::2]
for chi in (1.0, 56.0):
    th = {c[0]: [] for c in cases}
    for sd in sides:
        tau = C[sd + "|tau"]
        nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]
        spec = tau[tau > 0].astype(np.float64)
        K = 2 * chi * (s_p * T / (2 * eta)) / ((r / NTOK) * math.sqrt(nm.NU))
        for name, pi, sg in cases:
            th[name].append(theta_pi(spec, K, 1.5 * T * sg, pi))
    b = np.array(th[cases[0][0]])
    print(f"{st} chi={chi:.0f}  n={len(b)} sides; base theta=0 share {np.mean(b == 0):.2f}", flush=True)
    for name, *_ in cases[1:]:
        x = np.array(th[name])
        pos = (b > 0) & np.isfinite(x) & (x > 0)
        rr = x[pos] / b[pos]
        q = (lambda a: f"{np.median(a):.2f} [{np.quantile(a, .1):.2f}, {np.quantile(a, .9):.2f}]") if len(rr) else (lambda a: "n/a")
        print(f"   {name:40s} theta/theta_base {q(rr)} on {pos.sum()} sides with both > 0;  theta=0 share "
              f"{np.mean(x == 0):.2f}, inf share {np.mean(~np.isfinite(x)):.2f}", flush=True)
print("FAMPERS_OK")
