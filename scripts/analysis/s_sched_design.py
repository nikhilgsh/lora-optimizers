"""Schedule tests in merged-step units S for PoLoRA (kl-diag-polar-lora), Llama-3.2-1B / OpenMathInstruct-2, T=4000.

S(t) = median over the 112 LoRA pairs of ||B dA + dB A||_F (s_loss_dataset: lr(t) * product_tangent_over_lr_median
for lr-scheduled runs; the --cw_step_schedule target for S-scheduled runs). Loss models: s_loss_model.fit_joint
fits in results/s_loss_model/fits.json (default "M2+M3p joint"; alternatives "M3p joint", "M5b joint (step clock)").

Subcommands (all write under results/s_sched/):
  wave1   Arm A schedule json (linear S from S0=0.10 at step 1, S(t) = S0 (T+1-t)/T, the shape of the HF `linear`
          lr) and predictions.json for Ref (lr linear-decay-to-0, peak 0.055) and A at r16/r256. Ref's S(t) is
          predicted as lr_T4000(t) * g(t), g = product_tangent_over_lr_median of a 9000-step source run
          (r256: lin0 lr 0.055; r16: cosine lr 0.055 -- no r16 lin0 run exists), steps 1..4000.
  replay  B schedules: Ref's own logged S(t) (after Ref finishes).
  round1  model-guided shape search, family S(t) = S0 (1 + b e^(-t/tau_b)) phi(t/T), phi = 1 for u < 1-c else
          ((1-u)/c)^p; grid predictions under three models, a free-form optimum under M2+M3p, design picks.

    python scripts/analysis/s_sched_design.py wave1|replay|round1
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os

import numpy as np

from lora_playground import s_loss_model as M
from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
OUT = os.path.join(ROOT, "results/s_sched")
SCHED = os.path.join(OUT, "schedules")
T = 4000
SIGMA = 0.0017  # packed_v1 AdamW multiseed sigma, conservative rounding (paper/paper_plots.ipynb SIGMA)
PEAK_LR = 0.055
MODELS = ("M2+M3p joint", "M3p joint", "M5b joint (step clock)")
SOURCES = {256: "logs/rebuttal_lin0_polora_llama32_openmath_r256/run_info/logs/log_1.out",
           16: "logs/e3_cosine_kldiag_llama32_openmath/run_info/logs/log_08.out"}
_spec = importlib.util.spec_from_file_location("s_loss_dataset", os.path.join(os.path.dirname(__file__), "s_loss_dataset.py"))
DS = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(DS)
_FITS = None


def fits():
    global _FITS
    if _FITS is None:
        _FITS = json.load(open(os.path.join(ROOT, "results/s_loss_model/fits.json")))["params"]
    return _FITS


def predict(S_full, rank, model="M2+M3p joint", steps=(T,)):
    """Predicted eval loss at `steps` for per-step S (S_full[k-1] = S at step k) under a fitted joint model."""
    P = fits()[model]
    th = np.asarray(P["theta"])
    return np.asarray(M.predict_group(th, len(P["ranks"]), P["ranks"].index(rank), P["law"], np.asarray(S_full, float),
                                      np.asarray(steps)))


def lr_linear(peak=PEAK_LR, n=T):
    """HF `linear` scheduler, warmup 0: the lr applied at step k = 1..n is peak (n + 1 - k) / n."""
    k = np.arange(1, n + 1)
    return peak * (n + 1 - k) / n


def g_of_t(path, n=T):
    """product_tangent_over_lr_median vs step, linearly interpolated to steps 1..n (clamped at the ends)."""
    _, _, med, _, _ = DS.read_events(os.path.join(ROOT, path))
    st = np.array(sorted(med)); g = np.array([med[s] for s in st])
    return np.interp(np.arange(1, n + 1), st, g)


def knots_json(S_full, path, note, every=100):
    """Piecewise-linear --cw_step_schedule json through steps 1, every, 2*every, ..., T."""
    st = sorted({1, *range(every, T + 1, every)})
    S = [float(S_full[s - 1]) for s in st]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({"stat": "median", "steps": st, "S": S, "note": note}, open(path, "w"), indent=0)
    return np.interp(np.arange(1, T + 1), st, S)  # what the optimizer will impose


def dL_dtau(S_full, rank, model="M2+M3p joint", eps=1e-3):
    """d L_T / d tau along a uniform rescaling S -> (1+eps) S (tau = sum S), central difference."""
    tau = S_full.sum()
    lp, lm = predict(S_full * (1 + eps), rank, model)[0], predict(S_full * (1 - eps), rank, model)[0]
    return (lp - lm) / (2 * eps * tau)


def wave1():
    pred = {"T": T, "sigma": SIGMA, "model": "M2+M3p joint (results/s_loss_model/fits.json)",
            "S_definition": "median over 112 pairs of ||B dA + dB A||_F; tau = sum_{t=1..T} S_t", "arms": {}}
    A_full = knots_json(0.10 * (T + 1 - np.arange(1, T + 1)) / T, os.path.join(SCHED, "A_linS0.10_T4000.json"),
                        "Arm A: S(t) = 0.10 (4001 - t)/4000, the HF linear lr shape in S units")
    for r in (16, 256):
        g = g_of_t(SOURCES[r])
        ref = lr_linear() * g
        rows = {}
        for name, S in (("Ref", ref), ("A", A_full)):
            rows[name] = dict(tau=float(S.sum()), S_at=[float(S[k - 1]) for k in (1, 1000, 2000, 3000, 4000)],
                              **{f"L_{m}": float(predict(S, r, m)[0]) for m in MODELS})
        dl = dL_dtau(ref, r)
        dtau = rows["A"]["tau"] - rows["Ref"]["tau"]
        rows["H2_mechanism"] = dict(
            dL_dtau_at_Ref=float(dl), delta_tau_A_minus_Ref=float(dtau), linear_pred_A_minus_Ref=float(dl * dtau),
            model_pred_A_minus_Ref=rows["A"]["L_M2+M3p joint"] - rows["Ref"]["L_M2+M3p joint"],
            statement="A - Ref = (dL/dtau) * delta_tau (linearised) ; full-model difference given alongside")
        rows["Ref"]["S_prediction_source"] = (f"lr_linear(peak 0.055, T=4000) x g(t) from {SOURCES[r]}"
                                              + ("" if r == 256 else " (cosine lr 0.055, T=9000: no r16 lin0 run exists)"))
        pred["arms"][f"r{r}"] = rows
    os.makedirs(OUT, exist_ok=True)
    json.dump(pred, open(os.path.join(OUT, "predictions.json"), "w"), indent=1)
    for r, rows in pred["arms"].items():
        for a in ("Ref", "A"):
            x = rows[a]
            print(f"{r} {a:<3} tau {x['tau']:7.2f}  S(1,1k,2k,3k,4k) " + " ".join(f"{v:.4f}" for v in x["S_at"])
                  + "  L " + "  ".join(f"{m.split()[0]} {x['L_' + m]:.4f}" for m in MODELS))
        h = rows["H2_mechanism"]
        print(f"{r} dL/dtau {h['dL_dtau_at_Ref']:+.3e}  dtau {h['delta_tau_A_minus_Ref']:+.2f}  "
              f"linear A-Ref {h['linear_pred_A_minus_Ref']:+.4f}  model A-Ref {h['model_pred_A_minus_Ref']:+.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["wave1"])
    a = ap.parse_args()
    {"wave1": wave1}[a.cmd]()


if __name__ == "__main__":
    main()
