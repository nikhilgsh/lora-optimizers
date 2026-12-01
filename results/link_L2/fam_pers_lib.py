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


