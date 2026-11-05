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


def predict(params, r, eval_steps):
    return predict_geom(params, _geometry(r, eval_steps))


def fit(runs, rate="S", min_step=500, x0=None):
    """Least-squares fit over all eval points >= min_step of the given runs."""
    data = []
    for run in runs:
        ks = np.array(sorted(s for s in run["eval"] if s >= min_step))
        data.append((_geometry(run[rate], ks), np.array([run["eval"][k] for k in ks])))

    def resid(p):
        return np.concatenate([predict_geom(p, g) - y for g, y in data])

    scale = np.median([np.mean(run[rate]) for run in runs])
    if x0 is None:
        x0 = [0.3, np.log(0.1), np.log(scale * 100), 0.5, np.log(1.0 / scale), np.log(scale * 100), 1.0]
    res = least_squares(resid, x0, method="trf", max_nfev=4000)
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
