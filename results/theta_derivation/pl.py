"""Power-law continuum: stationarity in (ζ, X) and the budget relation."""
import math, sys, numpy as np
from scipy.optimize import brentq
sys.path.insert(0, "/tmp/thetaderiv"); import fam

def _grid(p, X, n=4000):
    lx = np.linspace(math.log(1e-7), math.log(X), n); x = np.exp(lx)
    xp = x ** p; w = 1 / (1 + xp); m = xp / (1 + xp) ** 2
    return lx, x, xp, w, m

def I(p, X):
    lx, x, xp, w, m = _grid(p, X); return float(np.trapz(m * x, lx))

def cov(zeta, p, Z, X):
    lx, x, xp, w, m = _grid(p, X); wt = m * x
    A = fam.gp(zeta * w, Z) * (1 + xp) / xp          # g'(z)(τ+θ)/θ
    H = xp / (1 + xp)                                   # θ/(τ+θ)
    Mw = np.trapz(wt, lx)
    return float(np.trapz(wt * A * H, lx) / Mw - np.trapz(wt * A, lx) * np.trapz(wt * H, lx) / Mw ** 2)

def zeta_star(p, Z, X):
    f = lambda lz: cov(math.exp(lz), p, Z, X)
    zs = np.linspace(math.log(1e-3), math.log(40), 120); v = [f(z) for z in zs]
    for i in range(len(zs) - 1):
        if v[i] < 0 <= v[i + 1] or v[i] > 0 >= v[i + 1]:
            return math.exp(brentq(f, zs[i], zs[i + 1]))
    return float("nan")

def theta_pl(trT, d, p, Keff, Z):
    """θ on τ_j = τ1 j^{-p}, τ1 = trT/H_d(p): solve X from ζ*(p,Z,X)² = K² τ1 k^{-(p+1)}/I(p,X), k = d/X."""
    tau1 = trT / float((np.arange(1, d + 1) ** -p).sum())
    def r(lX):
        X = math.exp(lX); k = d / X
        return math.log(zeta_star(p, Z, X) ** 2 * I(p, X)) - math.log(Keff ** 2 * tau1 * k ** -(p + 1))
    lXs = np.linspace(math.log(0.05), math.log(2000), 40); v = [r(l) for l in lXs]
    for i in range(len(lXs) - 1):
        if np.isfinite(v[i]) and np.isfinite(v[i+1]) and np.sign(v[i]) != np.sign(v[i + 1]):
            X = math.exp(brentq(r, lXs[i], lXs[i + 1], xtol=1e-4)); return tau1 * (X / d) ** p, X
    return float("nan"), float("nan")
