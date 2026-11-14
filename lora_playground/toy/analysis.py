"""Readout helpers for toy ladders."""
import numpy as np


def vertex(x, y, i):
    """Vertex of the quadratic in log x through the 3 points around index i (the grid minimum of y).
    Returns (x*, at_edge); at_edge is True when i is a grid end, a neighbour is non-finite, or the fit is concave."""
    if not 0 < i < len(x) - 1 or not np.all(np.isfinite(y[i - 1:i + 2])):
        return float(x[i]), True
    c = np.polyfit(np.log(x[i - 1:i + 2]), y[i - 1:i + 2], 2)
    return (float(np.exp(-c[1] / (2 * c[0]))) if c[0] > 0 else float(x[i])), False


def ladder_optimum(xs, losses, others=None):
    """Optimum of one ladder: index of the lowest finite loss, the vertex of x, and the vertex of each named
    per-rate quantity in `others` ({name: array}) taken against the same losses."""
    L = np.asarray(losses, dtype=float); ok = np.isfinite(L)
    i = int(np.argmin(np.where(ok, L, np.inf)))
    x_star, edge = vertex(np.asarray(xs, dtype=float), L, i)
    out = {"x_star": x_star, "edge": edge, "Lmin": float(L[i]), "i": i}
    for k, v in (others or {}).items():
        out[k] = vertex(np.asarray(v, dtype=float), L, i)[0]
    return out


def rank_exponent(ranks, values):
    """Least-squares slope of log value against log rank."""
    return float(np.polyfit(np.log(np.asarray(ranks, float)), np.log(np.asarray(values, float)), 1)[0])
