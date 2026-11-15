"""Helpers shared by the nonlinear toys (nonlinear_h2, deep): sampled-label / exact-KL CE and MSE losses, eval-set
means in chunks, the one-step factor-path probe, and the per-rank ladder summary. Library-only (no main)."""
import numpy as np
import torch

from lora_playground.toy.analysis import vertex
from lora_playground.toy.linalg import log_softmax_cls


def lr_ladder(a):
    """log-spaced rate ladder lr_min .. lr_max, n_lr points"""
    return list(np.exp(np.linspace(np.log(a.lr_min), np.log(a.lr_max), a.n_lr)))


def sample_loss(z, tgt, kind, temp=1.0, labels=None):
    """Mean over samples (last dim) of logits z (..., K, n). kind 'ce': tgt = teacher logits; labels (1 x n) given ->
    sampled-label CE, else KL(teacher || student), both at temperature temp. kind 'mse': 1/2 ||z - labels||^2 when
    labels are given, else 1/2 ||z - tgt||^2."""
    if kind == "ce":
        ls = log_softmax_cls(z / temp, -2)
        if labels is not None:
            return -ls.gather(-2, labels.expand(z.shape[:-2] + (1, labels.shape[-1]))).squeeze(-2).mean(-1)
        lt = log_softmax_cls(tgt / temp, -2)
        return (lt.exp() * (lt - ls)).sum(-2).mean(-1)
    return 0.5 * (z - tgt).square().sum(-2).mean(-1) if labels is None else 0.5 * (z - labels).square().sum(-2).mean(-1)


def set_mean(f, Xe, chunk=1024):
    """Mean of the per-sample-mean loss f(X, sl) over the eval inputs Xe (d x n_eval), in column chunks; sl is the
    chunk's column slice (to index matching targets)."""
    tot = 0
    for i in range(0, Xe.shape[1], chunk):
        sl = slice(i, i + chunk); X = Xe[:, sl]
        tot = tot + f(X, sl) * X.shape[1]
    return tot / Xe.shape[1]


def factor_path_probe(ev, A, B, dA, dB):
    """train.py loss_delta convention along (A + t dA, B + t dB): returns f(0), a = 4 f(1/2) - f(1), b = 2 (f(1) - 2 f(1/2)),
    f(1), with ev(A, B) the eval loss per rate."""
    f0 = ev(A, B); fh = ev(A + dA / 2, B + dB / 2) - f0
    f1 = ev(A + dA, B + dB) - f0
    return f0, 4 * fh - f1, 2 * (f1 - 2 * fh), f1


def summarize_rank(v, lrs):
    """Adds S_star, eta_star (loss-vertex in Sbar and eta), edge, Lmin, i_best to one rank's record; returns i_best."""
    Lv, Sv = np.array(v["loss"]), np.array(v["Sbar"]); i = int(np.nanargmin(np.where(np.isfinite(Lv), Lv, np.inf)))
    v["S_star"], e1 = vertex(Sv, Lv, i); v["eta_star"], e2 = vertex(np.array(lrs), Lv, i)
    v["edge"], v["Lmin"], v["i_best"] = bool(e1 or e2), float(Lv[i]), i
    return i
