"""Functional scaling law (FSL) fit in realized-step time, for schedule-aware S* transfer.

Model (Liu et al. 2026, arXiv:2608.24814, eq. E.1), driven by a per-step rate r_j:

    t_k = sum_{j<=k} r_j
    L_k = L_inf + C1 (B1 + t_k)^(-a1) + C2 sum_{j<=k} (B2 + t_k - t_j)^(-a2) r_j^2

Two choices of rate: r_j = S(j) (realized median merged step, "S-FSL", our analogue of their
ELR since W0 is frozen and ||W|| ~ ||W0||), and r_j = eta_j (nominal lr, "lr-FSL").
S(j) is logged every 100 steps and linearly interpolated to every step.
"""
from __future__ import annotations

import glob
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import least_squares

from lora_playground import sstar_collapse as sc
from lora_playground.workloads import DEFAULT_LOGS_ROOT


def _rate_schedule(steps, vals, T):
    k = np.arange(1, T + 1)
    return np.interp(k, steps, vals)


def run_from_constant(run, T=9000):
    """Constant-lr PoLoRA run (optim_step product_tangent_over_lr_median) -> dict(S, eta, eval)."""
    st = np.array(sorted(run["med"]))
    S = _rate_schedule(st, run["cfg"]["lr"] * np.array([run["med"][s] for s in st]), T)
    return {"S": S, "eta": np.full(T, run["cfg"]["lr"]), "eval": run["eval"], "cfg": run["cfg"]}


def run_from_merged(path, T=9000):
    """Any run with merged_step events (per-step lr + merged median) -> dict(S, eta, eval)."""
    log = sc.read_log(path)
    st, lr, m = [], [], []
    for line in open(path):
        if '"event": "merged_step"' in line:
            e = json.loads(line)
            st.append(e["step"]); lr.append(e["lr"]); m.append(e["merged_tangent_over_lr_median"])
    st, lr, m = map(np.array, (st, lr, m))
    return {"S": _rate_schedule(st, lr * m, T), "eta": _rate_schedule(st, lr, T), "eval": log["eval"], "cfg": log["cfg"]}


BLOCK = 50  # noise sum over blocks of BLOCK steps (rate is interpolated from 100-step logs anyway)


def _geometry(r, eval_steps):
    """Precompute, once per run: t at the eval steps, block midpoint times, block weights
    sum_{j in block} r_j^2, and the (n_eval, n_block) mask of blocks that end at or before each eval."""
    t = np.cumsum(r)
    nb = len(r) // BLOCK
    rb2 = (r[: nb * BLOCK] ** 2).reshape(nb, BLOCK).sum(1)
    ends = (np.arange(nb) + 1) * BLOCK
    tmid = t[ends - BLOCK // 2 - 1]
    tk = t[np.asarray(eval_steps) - 1]
    mask = ends[None, :] <= np.asarray(eval_steps)[:, None]
    lag = np.where(mask, tk[:, None] - tmid[None, :], 0.0)
    return tk, rb2, mask, lag


def predict_geom(params, geom):
    L_inf, logC1, logB1, a1, logC2, logB2, a2 = params
    tk, rb2, mask, lag = geom
    noise = (mask * (np.exp(logB2) + lag) ** (-a2) * rb2[None, :]).sum(1)
    return L_inf + np.exp(logC1) * (np.exp(logB1) + tk) ** (-a1) + np.exp(logC2) * noise


def _stack_geoms(geoms):
    """Flatten per-run geometries into one system over all eval points: tk (N,), and the in-mask
    (eval, block) entries only, as weights rb2 and lags (nnz,), grouped by eval row so the noise sum
    is a segmented reduction (np.add.reduceat at `starts` for the rows that have >= 1 block)."""
    tk, w, lag, counts = [], [], [], []
    for t, rb2, mask, lg in geoms:
        tk.append(t)
        w.append(np.broadcast_to(rb2[None, :], mask.shape)[mask])
        lag.append(lg[mask])
        counts.append(mask.sum(1))
    counts = np.concatenate(counts)
    rows = np.flatnonzero(counts)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])[rows]
    return np.concatenate(tk), np.concatenate(w), np.concatenate(lag), rows, starts


def _pred_and_jac(params, stacked):
    """Model prediction and its (N, 7) Jacobian w.r.t. params, sharing one forward pass.

    T1 = C1 x1^(-a1), x1 = B1 + t;  T2 = C2 sum_b w_b X2_b^(-a2), X2 = B2 + lag;
    dT1/dlogC1 = T1, dT1/dlogB1 = -a1 T1 B1/x1, dT1/da1 = -log(x1) T1, and likewise for T2."""
    L_inf, logC1, logB1, a1, logC2, logB2, a2 = params
    tk, w, lag, rows, starts = stacked
    C1, B1, C2, B2 = np.exp(logC1), np.exp(logB1), np.exp(logC2), np.exp(logB2)
    x1 = B1 + tk
    lx1 = np.log(x1)
    T1 = C1 * np.exp(-a1 * lx1)
    X2 = B2 + lag
    lX2 = np.log(X2)
    P2 = w * np.exp(-a2 * lX2)
    S = np.zeros((3, len(tk)), dtype=P2.dtype)  # rows: sum P2, sum P2/X2, sum P2 log X2
    S[:, rows] = np.add.reduceat(np.stack([P2, P2 / X2, P2 * lX2]), starts, axis=1)
    T2 = C2 * S[0]
    J = np.empty((len(tk), 7), dtype=T2.dtype)
    J[:, 0] = 1.0
    J[:, 1] = T1
    J[:, 2] = -a1 * B1 * T1 / x1
    J[:, 3] = -lx1 * T1
    J[:, 4] = T2
    J[:, 5] = -a2 * B2 * C2 * S[1]
    J[:, 6] = -C2 * S[2]
    return L_inf + T1 + T2, J


class _ResidJac:
    """Residuals and Jacobian for least_squares (fun=self.resid, jac=self.jac); the forward pass
    is cached on params so the jac call at the point just evaluated reuses it.
    log=False: pred - y.  log=True: log(clip(pred, 1e-6)) - y (y already log), zero gradient where clipped."""

    def __init__(self, geoms, y, log):
        self.stacked, self.y, self.log = _stack_geoms(geoms), y, log
        self._key = None

    def _eval(self, p):
        key = np.asarray(p, dtype=float).tobytes()
        if key != self._key:
            pred, J = _pred_and_jac(p, self.stacked)
            if self.log:
                r = np.log(np.clip(pred, 1e-6, None)) - self.y  # clip propagates nan, as before
                J = J * np.where(pred < 1e-6, 0.0, 1.0 / np.clip(pred, 1e-6, None))[:, None]
            else:
                r = pred - self.y
            self._key, self._r, self._J = key, r, J
        return self._r, self._J

    def resid(self, p):
        return self._eval(p)[0]

    def jac(self, p):
        return self._eval(p)[1]


def predict(params, r, eval_steps):
    return predict_geom(params, _geometry(r, eval_steps))


def fit(runs, rate="S", min_step=500, x0=None):
    """Least-squares fit over all eval points >= min_step of the given runs."""
    data = []
    for run in runs:
        ks = np.array(sorted(s for s in run["eval"] if s >= min_step))
        data.append((_geometry(run[rate], ks), np.array([run["eval"][k] for k in ks])))

    rj = _ResidJac([g for g, _ in data], np.concatenate([y for _, y in data]), log=False)

    scale = np.median([np.mean(run[rate]) for run in runs])
    if x0 is None:
        x0 = [0.3, np.log(0.1), np.log(scale * 100), 0.5, np.log(1.0 / scale), np.log(scale * 100), 1.0]
    res = least_squares(rj.resid, x0, jac=rj.jac, method="trf", max_nfev=4000)
    return res.x, float(np.sqrt(np.mean(res.fun ** 2)))


def load_llama_openmath(r, logs_root=DEFAULT_LOGS_ROOT):
    """Constant-lr grid (sstar_collapse selection) and cosine grid for one rank."""
    const = [run_from_constant(run) for (rr, _), run in sorted(sc.load_grid(logs_root=logs_root).items()) if rr == r]
    cos = []
    for g in ("e3_cosine_kldiag_llama32_openmath", "e3_cosine_kldiag_llama32_openmath_r16r256_lrext"):
        for f in sorted(glob.glob(f"{logs_root}/{g}/run_info/logs/log_*.out")):
            run = run_from_merged(f)
            if run["cfg"] and run["cfg"]["lora_r"] == r and 9000 in run["eval"]:
                cos.append(run)
    return const, cos


_MS_STATE = None  # (rj, huber_delta) for multistart workers; inherited through fork


def _ms_worker_init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    try:  # env vars do not reach a BLAS pool the parent already initialized
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass


def _ms_one(x0):
    rj, huber_delta, bounds = _MS_STATE
    try:
        res = least_squares(rj.resid, x0, jac=rj.jac, loss="huber", f_scale=huber_delta, method="trf", max_nfev=400,
                            bounds=bounds)
    except ValueError:
        return None
    if np.all(np.isfinite(res.x)):
        return res.x, float(2 * res.cost / len(res.fun))
    return None


def fit_multistart(runs, rate="S", min_step=500, n_starts=100, seed=0, huber_delta=1e-3, n_jobs=1, L_inf_bounds=None):
    """Multi-start fit (Huber loss on log-loss residuals, after Mlodozeniec & Frei, arXiv:2610.34514).
    Returns [(params, fitting_loss)] sorted by loss, one per start; use near_optimal() for the envelope.
    n_jobs > 1 runs the starts in a fork-context process pool (one BLAS thread per worker); all x0 are
    drawn up front from the same rng, so the result is identical to n_jobs=1.
    L_inf_bounds=(lo, hi) constrains the loss floor (other parameters stay free); None = unconstrained."""
    global _MS_STATE
    data = []
    for run in runs:
        ks = np.array(sorted(s for s in run["eval"] if s >= min_step))
        data.append((_geometry(run[rate], ks), np.log(np.array([run["eval"][k] for k in ks]))))

    rj = _ResidJac([g for g, _ in data], np.concatenate([y for _, y in data]), log=True)

    scale = np.median([np.mean(run[rate]) for run in runs])
    rng = np.random.default_rng(seed)
    lo = np.array([0.0, -8, np.log(scale) - 2, 0.01, -6 - np.log(scale), np.log(scale) - 2, 0.1])
    hi = np.array([0.6, 2, np.log(scale) + 12, 3.0, 6 - np.log(scale), np.log(scale) + 12, 4.0])
    bounds = (-np.inf, np.inf)
    if L_inf_bounds is not None:
        lo[0], hi[0] = L_inf_bounds
        blo = np.full(7, -np.inf); bhi = np.full(7, np.inf); blo[0], bhi[0] = L_inf_bounds
        bounds = (blo, bhi)
    x0s = [lo + rng.random(7) * (hi - lo) for _ in range(n_starts)]
    _MS_STATE = (rj, huber_delta, bounds)
    try:
        if n_jobs == 1:
            out = [_ms_one(x0) for x0 in x0s]
        else:
            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx, initializer=_ms_worker_init) as ex:
                out = list(ex.map(_ms_one, x0s, chunksize=max(1, n_starts // (4 * n_jobs))))
    finally:
        _MS_STATE = None
    return sorted([f for f in out if f is not None], key=lambda f: f[1])


def near_optimal(fits, eps=0.01):
    """Fits whose loss is within (1 + eps) of the best."""
    best = fits[0][1]
    return [p for p, l in fits if l <= best * (1 + eps)]
