"""Shared-S* collapse of loss against realized merged-step size, and per-layer step dumps.

Model (per rank r, at step t), fit across an lr grid:

    L_r(t; S) = g_r(t) + c_r(t) * (log S - log S*_t)^2

    S = S̄_run(t) = mean over logged steps s <= t of lr * product_tangent_over_lr_median(s)

where ``product_tangent_over_lr`` is, per LoRA pair, ||B dA + dB A||_F / lr (optim.py
``_cw_diag_record``) and ``_median`` is its median over the 112 pairs (``_emit_optim_diagnostics``).
g_r is the fitted loss at the optimum (parabola floor), c_r the curvature in log S, and S* the
optimum shared across ranks. Fit and run selection mirror results/magnitude_headroom/sstar_joint_fit.py,
which produced previews/sstar_normalized_collapse.png.

Per-layer arrays come from the ``optim_pairs`` event (every 500 steps), whose entries are in the
optimizer's shape-group order (optim.py ``_cw_apply_grouped``: pairs bucketed by (d_in, d_out) in
first-appearance order), NOT in model order. ``record_layer_names`` rebuilds the names.
"""
from __future__ import annotations

import glob
import json
from collections import OrderedDict

from lora_playground.workloads import DEFAULT_LOGS_ROOT

import numpy as np

# Llama-style decoder block, in named_modules order, with (d_in, d_out) per projection.
LLAMA32_1B_SHAPES = OrderedDict([
    ("q_proj", (2048, 2048)), ("k_proj", (2048, 512)), ("v_proj", (2048, 512)),
    ("o_proj", (2048, 2048)), ("gate_proj", (2048, 8192)), ("up_proj", (2048, 8192)),
    ("down_proj", (8192, 2048)),
])

# Run selection used by sstar_joint_fit.py (Llama-3.2-1B / openmath, kl-diag PoLoRA, seed 0, 9000 steps).
SSTAR_GROUPS = {
    16: ["e1_kldiag_llama32_openmath_r16r32_bw", "lrext_kldiag_openmath_r16_g017_bw"],
    32: ["e1_kldiag_llama32_openmath_r16r32_bw", "e2_lrgrid_sqrt3_kldiag_llama32_openmath"],
    64: ["e1_kldiag_llama32_openmath_r64_bw", "e2_lrgrid_sqrt3_kldiag_llama32_openmath"],
    128: ["e1_kldiag_llama32_openmath_r128_bw", "e2_lrgrid_sqrt3_kldiag_llama32_openmath"],
    256: ["e1_kldiag_llama32_openmath_r256_bw", "e2_lrgrid_sqrt3_kldiag_llama32_openmath"],
}
PERLAYER_GROUP = "e2_branchdecomp_kldiag_llama32_openmath"


def record_layer_names(n_layers=16, shapes=LLAMA32_1B_SHAPES):
    """Names of the optim_pairs entries, in the order the optimizer emits them."""
    model_order = [(l, m) for l in range(n_layers) for m in shapes]
    groups = OrderedDict()
    for l, m in model_order:
        groups.setdefault(shapes[m], []).append((l, m))
    return [lm for g in groups.values() for lm in g]


def read_log(path):
    """One run's log -> dict(cfg, eval{step: loss}, med{step: median ptl}, pairs{step: {key: array}})."""
    cfg, ev, med, pairs = None, {}, {}, {}
    for line in open(path):
        if cfg is None and '"event": "config"' in line:
            cfg = json.loads(line)
        elif '"event": "eval"' in line:
            e = json.loads(line); ev[e["step"]] = e["eval_loss"]
        elif '"event": "optim_step"' in line:
            e = json.loads(line)
            if "product_tangent_over_lr_median" in e:
                med[e["step"]] = e["product_tangent_over_lr_median"]
        elif '"optim_pairs"' in line:
            e = json.loads(line)
            pairs[e.pop("step")] = {k: np.asarray(v, float) for k, v in e.items() if k != "event"}
    return {"cfg": cfg, "eval": ev, "med": med, "pairs": pairs, "path": path}


def load_grid(groups=SSTAR_GROUPS, logs_root=DEFAULT_LOGS_ROOT, lr_range=(3e-3, 3e-2)):
    """{(r, lr): run} for the sstar fit, same filter (and first-wins dedupe) as sstar_joint_fit.py."""
    out = {}
    for r, gs in groups.items():
        for g in gs:
            for f in sorted(glob.glob(f"{logs_root}/{g}/run_info/logs/log_*.out")):
                run = read_log(f); cfg = run["cfg"]
                if (cfg and cfg["lora_r"] == r and cfg.get("max_steps") == 9000 and cfg.get("seed") == 0
                        and run["med"] and 9000 in run["eval"]
                        and cfg.get("precond") in (None, "product") and not cfg.get("cw_rebalance_every")
                        and lr_range[0] <= cfg["lr"] <= lr_range[1]):
                    out.setdefault((r, cfg["lr"]), run)
    return out


def load_perlayer(group=PERLAYER_GROUP, logs_root=DEFAULT_LOGS_ROOT):
    """{r: run} for the runs that carry optim_pairs dumps."""
    out = {}
    for f in sorted(glob.glob(f"{logs_root}/{group}/run_info/logs/log_*.out")):
        run = read_log(f)
        if run["pairs"]:
            out[run["cfg"]["lora_r"]] = run
    return out


def s_bar(run, t):
    """S̄_run(t): mean over logged steps <= t of lr * median_ℓ ptl_ℓ."""
    return run["cfg"]["lr"] * float(np.mean([v for s, v in run["med"].items() if s <= t]))


def collapse_points(grid, t):
    """{r: array[(log S̄, L), ...]} sorted by log S̄."""
    X = {}
    for (r, _), run in grid.items():
        if t in run["eval"]:
            X.setdefault(r, []).append((np.log(s_bar(run, t)), run["eval"][t]))
    return {r: np.array(sorted(v)) for r, v in sorted(X.items())}


def fit_shared_sstar(X, grid=np.linspace(-5.5, -2.5, 3001)):
    """Model A: shared log S*, per-rank (g_r, c_r). Returns (log S*, {r: (g_r, c_r)}, rss)."""
    best = None
    for ls in grid:
        rss, P = 0.0, {}
        for r, pts in X.items():
            x, L = pts[:, 0], pts[:, 1]
            M = np.stack([np.ones_like(x), (x - ls) ** 2], 1)
            coef, *_ = np.linalg.lstsq(M, L, rcond=None)
            rss += float(((M @ coef - L) ** 2).sum()); P[r] = (float(coef[0]), float(coef[1]))
        if best is None or rss < best[2]:
            best = (float(ls), P, rss)
    return best
