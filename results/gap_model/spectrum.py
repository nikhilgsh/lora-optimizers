"""Spectrum model of eps P^1/2 H P^1/2 per state (docs/notes/gap_model.md, Part A): the measured top Ritz values plus a
parametric bulk constrained by the trace, on one rank grid shared by every state, family and arm.

Families for the bulk (ranks k > K, K = number of measured top values; R = trace - sum of the top values, D = number of
adapter parameters = dimension of the operator):
  pl_cont  z_k = z_K (k/K)^-alpha for K < k <= D, alpha solved so the bulk sums to R (continuous at k = K)
  pl_fit   z_k = A k^-alpha with (A, alpha) the least-squares fit of log z_k on log k over the top values (k >= 3),
           extended from k = K+1 until the bulk sums to R (sharp cutoff N); if D is reached first, alpha is lowered
  flat     R spread evenly over the D - K bulk modes (the least concentrated bulk: lowest finite-time energy)
  conc     R on N = R / z_K modes all at z_K (the most concentrated bulk below z_K: highest finite-time energy)
"""
import numpy as np
from scipy.optimize import brentq

# Llama-3.2-1B, r = 256, all 7 projections x 16 layers: sum over pairs of r (d_in + d_out)
D_ADAPTER = 16 * 256 * ((2048 + 2048) + (2048 + 512) + (2048 + 512) + (2048 + 2048) + 3 * (2048 + 8192))
FAMILIES = ("pl_cont", "pl_fit", "flat", "conc")


def rank_grid(K, D=D_ADAPTER, n_bins=600):
    """Bins of integer ranks K+1..D: edges (lo inclusive, hi exclusive) and counts."""
    e = np.unique(np.round(np.geomspace(K + 1, D + 1, n_bins + 1)).astype(np.int64))
    return e[:-1], e[1:], (e[1:] - e[:-1]).astype(np.float64)


def _pl_bin_sums(lo, hi, k0, alpha):
    """sum_{k=lo}^{hi-1} (k/k0)^-alpha per bin, by the midpoint integral (exact enough for bins of >= 1 rank)."""
    a, b = lo - 0.5, hi - 0.5
    if abs(alpha - 1.0) < 1e-9:
        return k0 * np.log(b / a)
    return k0 ** alpha * (b ** (1 - alpha) - a ** (1 - alpha)) / (1 - alpha)


def bulk(z_top, trace, family, D=D_ADAPTER, n_bins=600):
    """Per-bin mean eigenvalue of the bulk (ranks K+1..D) and diagnostics. Returns (zbin, info)."""
    z_top = np.sort(np.asarray(z_top, float))[::-1]
    K = len(z_top)
    lo, hi, cnt = rank_grid(K, D, n_bins)
    R = trace - z_top.sum()
    info = {"R": R, "K": K}
    if R <= 0:
        return np.zeros_like(cnt), {**info, "note": "trace below top sum"}
    zK = z_top[-1]
    if family == "pl_cont":
        f = lambda a: zK * _pl_bin_sums(lo, hi, K, a).sum() - R
        if f(1e-6) < 0:           # even a flat continuation at z_K over all D modes is short of R
            return np.full_like(cnt, R / cnt.sum()), {**info, "alpha": 0.0, "note": "R > zK*(D-K)"}
        alpha = brentq(f, 1e-6, 20.0, xtol=1e-12)
        zbin = zK * _pl_bin_sums(lo, hi, K, alpha) / cnt
        return zbin, {**info, "alpha": alpha}
    if family == "pl_fit":
        k = np.arange(1, K + 1)
        sel = k >= min(3, K)
        slope, icpt = np.polyfit(np.log(k[sel]), np.log(z_top[sel]), 1)
        alpha, A = -slope, np.exp(icpt)

        def tail(N, al, AA):    # bulk sum over ranks K+1..N
            return AA * _pl_bin_sums(np.array([K + 1]), np.array([N + 1]), 1.0, al)[0]
        if tail(D, alpha, A) < R:   # cannot reach R within D at the fitted exponent: lower alpha (A from z_K)
            al = brentq(lambda a: tail(D, a, zK * K ** a) - R, 1e-6, alpha, xtol=1e-12)
            A2, N = zK * K ** al, D
            zbin = A2 * _pl_bin_sums(lo, hi, 1.0, al) / cnt
            return zbin, {**info, "alpha_fit": alpha, "alpha": al, "N": N, "note": "alpha lowered to reach trace"}
        N = brentq(lambda n: tail(n, alpha, A) - R, K + 1, D)        # continuous cutoff
        hi_c = np.clip(np.minimum(hi, N + 1), lo, None).astype(float)  # bin upper edge at the cutoff
        s = A * _pl_bin_sums(lo.astype(float), hi_c, 1.0, alpha)
        zbin = s / cnt
        return zbin, {**info, "alpha": alpha, "A": A, "N": N}
    if family == "flat":
        return np.full_like(cnt, R / cnt.sum()), {**info, "z_bulk": R / cnt.sum()}
    if family == "conc":
        N = K + R / zK                    # ranks K+1..N at z_K (fractional last rank)
        cov = np.clip(np.minimum(hi, N + 1) - lo, 0, None)
        zbin = zK * np.minimum(cov, cnt) / cnt
        return zbin, {**info, "N": N}
    raise ValueError(family)


def check():
    """Bulk sums reproduce R for each family on a synthetic top-20."""
    z = 6.0 * np.arange(1, 21) ** -0.35
    lo, hi, cnt = rank_grid(20)
    for fam in FAMILIES:
        for T in (300.0, 2000.0, 8000.0):
            zb, inf = bulk(z, T, fam)
            tot = (zb * cnt).sum() + z.sum()
            assert abs(tot / T - 1) < 2e-3, (fam, T, tot, inf)
    return True


if __name__ == "__main__":
    print("D_ADAPTER", D_ADAPTER, "check", check())
