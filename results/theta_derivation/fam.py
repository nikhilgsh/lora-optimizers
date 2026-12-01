"""Best damping within the damped-inverse family, direct minimization of the continuum final loss (NM (1))."""
import math, sys
import numpy as np
from scipy.optimize import brentq, minimize_scalar
sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")  # scratch: reuse nm.phi/psi/NU
import nm

def g(z, Z):
    return np.exp(-z) + z**2 * nm.phi(z) / (2 * Z)

def gp(z, Z):
    return -np.exp(-z) + z * nm.psi(z) / Z

def F(th, tau, Keff, Z):
    w = tau / (tau + th); M = float((tau / (tau + th) ** 2).sum())
    zeta = Keff / math.sqrt(M)
    return float(g(zeta * w, Z).sum()), zeta

def theta_fam(tau, Keff, Z):
    lo, hi = math.log(tau.min() * 1e-6), math.log(tau.max() * 1e6)
    xs = np.linspace(lo, hi, 400); vals = [F(math.exp(x), tau, Keff, Z)[0] for x in xs]
    i = int(np.argmin(vals))
    if i == 0: return 0.0, F(math.exp(xs[0]), tau, Keff, Z)[1]
    if i == len(xs) - 1: return float('inf'), float('nan')
    r = minimize_scalar(lambda x: F(math.exp(x), tau, Keff, Z)[0], bracket=(xs[i-1], xs[i], xs[min(i+1, len(xs)-1)]), tol=1e-10)
    th = math.exp(r.x); return th, F(th, tau, Keff, Z)[1]

def cov_cond(th, tau, Keff, Z):
    """m-weighted covariance of A=g'(z)(τ+θ) and h=1/(τ+θ); zero at stationarity."""
    m = tau / (tau + th) ** 2; M = m.sum(); zeta = Keff / math.sqrt(M)
    z = zeta * tau / (tau + th); A = gp(z, Z) * (tau + th); h = 1 / (tau + th)
    return float((m * A * h).sum() / M - (m * A).sum() / M * (m * h).sum() / M)

def theta_bnd(tau, Keff, z0=1.0):
    # boundary rule: ζ = 2 z0  <=>  M = (Keff/(2 z0))^2
    rhs = (Keff / (2 * z0)) ** 2
    f = lambda lt: math.log(float((tau / (tau + math.exp(lt)) ** 2).sum()) / rhs)
    if f(math.log(tau.min() * 1e-12)) <= 0: return float("nan")
    return math.exp(brentq(f, math.log(tau.min() * 1e-12), math.log(tau.max() * 1e12)))

# leading-order p=1 equation g(ζ) = 1 - ζ/2
def zeta_lo(Z):
    return brentq(lambda s: g(np.array([s]), Z)[0] - 1 + s / 2, 1e-6, 2.0 - 1e-9)

def z_head(Z):
    return brentq(lambda z: gp(np.array([z]), Z)[0], 1e-6, 60.0)

def g_rho(z, Z, rho):
    return np.exp(-rho * z) / rho + z**2 * nm.phi(z) / (2 * Z)

def theta_fam_rho(tau, Keff, Z, rho):
    def Fr(th):
        w = tau / (tau + th); M = float((tau / (tau + th) ** 2).sum()); zeta = Keff / math.sqrt(M)
        return float(g_rho(zeta * w, Z, rho).sum())
    xs = np.linspace(math.log(tau.min() * 1e-6), math.log(tau.max() * 1e6), 400); v = [Fr(math.exp(x)) for x in xs]; i = int(np.argmin(v))
    if i == 0: return 0.0
    if i == len(xs) - 1: return float("inf")
    r = minimize_scalar(lambda x: Fr(math.exp(x)), bracket=(xs[i-1], xs[i], xs[i+1]), tol=1e-10); return math.exp(r.x)
