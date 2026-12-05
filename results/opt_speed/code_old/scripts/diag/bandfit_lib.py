"""Schedule-aware band-cell fits of measured eval-loss curves (thin layer over autolr.curve_cells).

The cell (autolr/curve_cells.py): band b has curvature lam_b, excess energy z_b, additive noise c_b; one update
at rate eta and batch B maps z_b -> (1 - eta lam_b)^2 z_b + eta^2/B c_b, and L_t = L_inf + sum_b z_b(t).
With lam fixed, L_t is linear in (L_inf, z(0), c): curve_cells.nnls_cell fits that by NNLS for curves that
share ONE batch size. This module adds, without changing the dynamics:
  * per-curve batch sizes (a B=16 and a B=128 curve in one fit) -- psi is linear in 1/B, so the design rows of
    each curve are built with its own B by curve_cells.bases;
  * L_inf held fixed (profile likelihood over L_inf);
  * prediction of a held-out curve and the split of a predicted trajectory into energy (phi z0) and
    noise (psi c) parts, per band.
General extension, kept here rather than in ~/auto-lr (not to be edited from this repo).
"""
import json

import numpy as np
from scipy.optimize import nnls

from autolr import curve_cells as cc


# ---------------------------------------------------------------- run logs and schedules
def read_log(path):
    """(cli_args, {step: eval event}) from a train_lora.py JSON-lines log (last eval per step wins)."""
    cfg, ev = None, {}
    for line in open(path):
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if cfg is None and "_cli_args" in d:
            cfg = d["_cli_args"]
        if d.get("event") == "eval":
            ev[int(d["step"])] = d
    return cfg, ev


def lr_multiplier(cfg, k):
    """HF scheduler multiplier for update index k (0-based), as transformers.get_scheduler builds it from the
    run's lr_scheduler_type / warmup_steps / max_steps (and lr_decay_frac / lr_decay_type for WSD)."""
    name, N, w = cfg["lr_scheduler_type"], int(cfg["max_steps"]), int(cfg.get("warmup_steps") or 0)
    k = np.asarray(k, float)
    if name == "constant":
        return np.ones_like(k)
    warm = np.where(k < w, k/max(w, 1), 1.)
    if name == "linear":
        return np.where(k < w, warm, np.maximum(0., (N - k)/max(1, N - w)))
    if name == "cosine":
        p = (k - w)/max(1, N - w)
        return np.where(k < w, warm, np.maximum(0., .5*(1 + np.cos(np.pi*p))))
    if name == "warmup_stable_decay":
        frac, typ = float(cfg["lr_decay_frac"]), cfg["lr_decay_type"]
        nd = int(frac*N)
        ns = N - w - nd
        p = (k - w - ns)/max(1, nd)
        if typ == "linear":
            dec = 1 - p
        elif typ == "cosine":
            dec = .5*(1 + np.cos(np.pi*p))
        else:
            raise ValueError(typ)
        return np.where(k < w, warm, np.where(k < w + ns, 1., np.maximum(0., dec)))
    raise ValueError(name)


def schedule(cfg):
    """Per-update rates eta[k], k = 0..max_steps-1."""
    N = int(cfg["max_steps"])
    return float(cfg["lr"])*lr_multiplier(cfg, np.arange(N))


def check_logged_lr(cfg, ev, rtol=1e-6):
    """Max relative error of the reconstructed schedule against the lr logged at each eval (the logged lr is
    the scheduler's value after `step` updates = the rate of update index `step`)."""
    worst = 0.
    for s, e in ev.items():
        pred = float(cfg["lr"])*float(lr_multiplier(cfg, s))
        ref = float(e["lr"])
        worst = max(worst, abs(pred - ref)/max(abs(ref), 1e-30) if ref else abs(pred))
    return worst


# ---------------------------------------------------------------- design and fits
_DESIGN_CACHE = {}


def design(lam, curve):
    """Rows [phi | psi] of one curve at its observation indices. curve: dict(eta, B, idx, y).
    Cached on (lam, eta, B, idx) contents."""
    lam = np.asarray(lam, float)
    eta = np.asarray(curve["eta"], float)
    idx = np.asarray(curve["idx"], float)
    key = (lam.tobytes(), eta.tobytes(), float(curve["B"]), idx.tobytes())
    if key not in _DESIGN_CACHE:
        phi, psi = cc.bases(lam, eta, curve["B"])
        _DESIGN_CACHE[key] = (cc.interp_rows(phi, idx), cc.interp_rows(psi, idx))
    return _DESIGN_CACHE[key]


def fit(lam, curves, L_inf=None, weights=None, c_fixed=None, z_fixed=None, visible_tol=1e-3):
    """NNLS fit of (L_inf, z0 >= 0, c >= 0) to curves with their own B.
    L_inf None -> fitted (>= 0); a number -> held fixed. c_fixed / z_fixed: hold that block fixed.
    visible_tol: z0_b is held at 0 for bands whose energy has decayed below this fraction (phi_b) at the FIRST
    observation of every fitted curve -- such energy is invisible in the data, and leaving it free lets NNLS park
    arbitrary mass there that a slower held-out schedule would then expose. None disables.
    Returns dict(L_inf, z0, c, rss, rmse per curve, n, z_visible)."""
    k = len(lam)
    blocks, ys, ws = [], [], []
    for j, cu in enumerate(curves):
        P, Q = design(lam, cu)
        blocks.append((P, Q))
        ys.append(np.asarray(cu["y"], float))
        ws.append(np.full(len(cu["y"]), 1. if weights is None else weights[j]))
    vis = np.ones(k, bool)
    if visible_tol is not None and z_fixed is None:
        vis = np.max([b[0][0] for b in blocks], axis=0) > visible_tol
    P = np.vstack([b[0] for b in blocks])*vis[None, :]
    Q = np.vstack([b[1] for b in blocks])
    y = np.concatenate(ys)
    w = np.sqrt(np.concatenate(ws))
    cols, fixed = [], np.zeros_like(y)
    if L_inf is None:
        cols.append(np.ones((len(y), 1)))
    else:
        fixed += L_inf
    if z_fixed is None:
        cols.append(P)
    else:
        fixed += P @ z_fixed
    if c_fixed is None:
        cols.append(Q)
    else:
        fixed += Q @ c_fixed
    X = np.hstack(cols)
    scale = np.linalg.norm(X*w[:, None], axis=0)
    scale[scale == 0] = 1.
    coef, _ = nnls(X*w[:, None]/scale, (y - fixed)*w, maxiter=100*X.shape[1])
    coef /= scale
    i = 0
    if L_inf is None:
        L_inf = float(coef[0]); i = 1
    z0 = z_fixed if z_fixed is not None else coef[i:i + k]
    i += 0 if z_fixed is not None else k
    c = c_fixed if c_fixed is not None else coef[i:i + k]
    pred = L_inf + P @ z0 + Q @ c
    off = np.cumsum([0] + [len(v) for v in ys])
    res = pred - y
    return dict(L_inf=float(L_inf), z0=np.asarray(z0)*vis, c=np.asarray(c), rss=float(np.sum(res**2)), n=len(y),
                z_visible=vis,
                rmse=[float(np.sqrt(np.mean(res[a:b]**2))) for a, b in zip(off[:-1], off[1:])])


def predict(lam, cell, curve, split=False):
    """Predicted loss at the curve's observation indices (and the energy / noise parts if split)."""
    P, Q = design(lam, curve)
    e, n = P @ cell["z0"], Q @ cell["c"]
    out = cell["L_inf"] + e + n
    return (out, e, n) if split else out


def rmse(a, b):
    """RMSE; inf when the prediction is non-finite (an unstable band, eta lam > 2)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(over="ignore", invalid="ignore"):
        v = float(np.sqrt(np.mean((a - b)**2)))
    return v if np.isfinite(v) else float("inf")


def peak_power(curve, p, ref):
    """Effective-rate map eta_eff(t) = ref (lr/ref)^p * eta(t)/lr: the run's PEAK lr enters as lr^p, the schedule
    shape is kept. p = 1 is the frozen-preconditioner SGD map. An empirical one-parameter extension."""
    d = dict(curve)
    d["eta"] = np.asarray(curve["eta"], float)*((curve["lr"]/ref)**p*ref/curve["lr"])
    return d


def profile_L_inf(lam, curves, grid, held=()):
    """Fit with L_inf fixed at each grid value; return in-sample RSS and held-out RMSE per value."""
    rows = []
    for L in grid:
        f = fit(lam, curves, L_inf=float(L))
        r = dict(L_inf=float(L), rss=f["rss"], n=f["n"])
        if held:
            r["held_rmse"] = [rmse(predict(lam, f, h), h["y"]) for h in held]
        rows.append(r)
    return rows


def profile_ci(rows, n_eff_frac=1.0, level=3.841):
    """Range of L_inf with RSS - min RSS <= level * sigma^2, sigma^2 = min RSS / (n_eff - 1); n_eff = n * frac
    (frac < 1 deflates for residual autocorrelation: fewer independent points -> larger sigma^2 per point
    is NOT what changes, the chi-square scale is; we scale sigma^2 by 1/frac)."""
    rss = np.array([r["rss"] for r in rows])
    L = np.array([r["L_inf"] for r in rows])
    n = rows[0]["n"]
    s2 = rss.min()/max(1, n - 1)/n_eff_frac
    ok = rss - rss.min() <= level*s2
    return float(L[np.argmin(rss)]), float(L[ok].min()), float(L[ok].max())


def lag1_autocorr(res):
    res = np.asarray(res, float) - np.mean(res)
    return float(np.sum(res[1:]*res[:-1])/np.sum(res**2))


def band_noise_stationary(lam, c, eta, B):
    """Stationary noise loss per band at constant eta: eta c / (B lam (2 - eta lam))."""
    lam = np.asarray(lam, float)
    return eta*np.asarray(c, float)/(B*lam*(2 - eta*lam))
