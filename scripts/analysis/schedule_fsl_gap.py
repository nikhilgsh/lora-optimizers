"""Does a better lr schedule widen PoLoRA's lead over Adam? FSL fit per optimizer, then optimize the schedule.

Setting: Llama-3.2-1B / OpenMathInstruct-2 / r=256, seed 0, 9000-step horizon.

Data per optimizer (Adam = `adamw`, PoLoRA = `kl-diag-polar-lora`):
  - constant-lr runs from the paper's pinned view (`paper.adamw_polora.all_workloads.v1`);
  - cosine-to-zero runs over 9000 steps (every cosine run of the arm in the workload);
  - PoLoRA only: cosine runs decayed fully at 6000 / 7000 / 8000 steps (held out, see below).
Runs whose final loss is non-finite or > 1 (diverged) are dropped.

Model: `lora_playground.fsl_fit` (Liu et al. 2026, arXiv:2608.24814 eq. E.1) with the nominal lr as the rate:
    t_k = sum_{j<=k} eta_j
    L_k = L_inf + C1 (B1 + t_k)^(-a1) + C2 sum_{j<=k} (B2 + t_k - t_j)^(-a2) eta_j^2
fitted separately per optimizer with `fit_multistart` (Huber on log loss, eval points >= step 500).

Outputs (printed, and JSON to results/schedule_fsl/):
  1. fit quality per run (RMSE of loss over eval points);
  2. held-out check: predicted vs actual final loss of the PoLoRA 6000/7000/8000-step cosine runs;
  3. best schedule per optimizer in the warmup-stable-decay family (peak eta inside the tried lr range,
     decay fraction f, linear or cosine decay to 0), its predicted final loss at 9000 steps, and the
     predicted step speedup: the smallest horizon N at which PoLoRA, re-optimizing its schedule for N,
     reaches Adam's predicted best 9000-step loss.

    python scripts/analysis/schedule_fsl_gap.py [--n_starts 64] [--n_jobs 16]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

from lora_playground import fsl_fit as F
from lora_playground.leaderboard import labeled_completed_runs
from lora_playground.loader import load_runs
from lora_playground.plotting import arms as A
from lora_playground.plotting.paper_figs import _adam_polora_comparison
from lora_playground.workloads import find_workload, workload_runs

T = 9000
OUT = Path("results/schedule_fsl")
HELDOUT_GROUPS = [f"rebuttal_cosine_ms{n}_polora_llama32_openmath_r256" for n in (6000, 7000, 8000)]


def cosine_eta(peak, n):
    k = np.arange(1, n + 1)
    return peak * 0.5 * (1 + np.cos(np.pi * k / n))


def wsd_eta(peak, n, frac, shape):
    """Constant at `peak`, then decay to 0 over the last `frac` of n steps (linear or cosine)."""
    k = np.arange(1, n + 1)
    d0 = n * (1 - frac)
    u = np.clip((k - d0) / max(n - d0, 1), 0, 1)
    dec = 1 - u if shape == "linear" else 0.5 * (1 + np.cos(np.pi * u))
    return peak * dec


def _eval_dict(hist):
    return {e["step"]: e["eval_loss"] for e in hist if "eval_loss" in e and "step" in e}


def _run(eta, hist, cfg, tag):
    ev = _eval_dict(hist)
    return {"eta": eta, "S": eta, "eval": ev, "cfg": cfg, "tag": tag}


def _ok(ev):
    last = ev[max(ev)]
    return math.isfinite(last) and last < 0.6


def load():
    wl = find_workload("meta-llama/Llama-3.2-1B", "openmath", 256)
    _, lab_const = _adam_polora_comparison(wl)
    cos = [(c, h) for c, h in workload_runs(wl) if c.get("lr_scheduler_type") == "cosine"]
    key = A.variant_key_fn({}, {"Adam": {**A.ADAMW, "lr_scheduler_type": "cosine"},
                                "PoLoRA": {**A.PROTO, "lr_scheduler_type": "cosine"}})
    lab_cos = labeled_completed_runs(cos, key, horizon=T)
    runs = {"Adam": []}
    for opt in runs:
        for lr, (_, hist) in sorted(lab_const[opt].items()):
            r = _run(np.full(T, lr), hist, {"lr": lr}, f"constant lr={lr:g}")
            if _ok(r["eval"]):
                runs[opt].append(r)
        for lr, (_, hist) in sorted(lab_cos.get(opt, {}).items()):
            r = _run(cosine_eta(lr, T), hist, {"lr": lr}, f"cosine lr={lr:g}")
            if _ok(r["eval"]):
                runs[opt].append(r)
    # PoLoRA: the S-rate loader (realized median merged step, logged every 100 steps).
    const, cos = F.load_llama_openmath(256)
    runs["PoLoRA"] = ([dict(r, tag=f"constant lr={r['cfg']['lr']:g}") for r in const]
                      + [dict(r, tag=f"cosine lr={r['cfg']['lr']:g}") for r in cos])
    held = []
    for g in HELDOUT_GROUPS:
        for f in sorted(glob.glob(f"logs/{g}/run_info/logs/log_*.out")):
            cfg = json.loads(next(l for l in open(f) if '"event": "config"' in l))
            n = cfg["max_steps"]
            r = F.run_from_merged(f, T=n)
            held.append(dict(r, tag=f"cosine lr={cfg['lr']:g} N={n}"))
    return runs, held


RATE = {"Adam": "eta", "PoLoRA": "S"}  # PoLoRA's schedule is optimized in S (settable via --cw_step_schedule)


def peak_grid(rs, rate, n=25):
    """Peak values inside the range the runs actually visited (no extrapolation)."""
    vals = np.concatenate([r[rate][500:] for r in rs])
    vals = vals[vals > 0]
    lo, hi = np.percentile(vals, 5), np.percentile(vals, 95)
    return np.exp(np.linspace(np.log(lo), np.log(hi), n))


def final_pred(params, eta):
    n = len(eta)
    return float(F.predict(params, eta, [n])[0])


def best_schedule(params, n, peaks, fracs=np.linspace(0.05, 1.0, 20), shapes=("linear", "cosine")):
    best = (np.inf, None)
    for p in peaks:
        L = final_pred(params, np.full(n, p))
        if L < best[0]:
            best = (L, ("constant", p, 0.0))
        for f in fracs:
            for s in shapes:
                L = final_pred(params, wsd_eta(p, n, f, s))
                if L < best[0]:
                    best = (L, (s, p, f))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_starts", type=int, default=64)
    ap.add_argument("--n_jobs", type=int, default=16)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs, held = load()
    report = {}
    fits = {}
    for opt, rs in runs.items():
        print(f"\n== {opt}: {len(rs)} runs: {[r['tag'] for r in rs]}")
        ms = F.fit_multistart(rs, rate=RATE[opt], n_starts=args.n_starts, n_jobs=args.n_jobs)
        params = ms[0][0]
        fits[opt] = params
        per_run = {}
        for r in rs:
            ks = sorted(s for s in r["eval"] if s >= 500)
            pred = F.predict(params, r[RATE[opt]], ks)
            act = np.array([r["eval"][k] for k in ks])
            per_run[r["tag"]] = dict(rmse=float(np.sqrt(np.mean((pred - act) ** 2))),
                                     final_actual=float(act[-1]), final_pred=float(pred[-1]))
            print(f"  {r['tag']:<22} rmse {per_run[r['tag']]['rmse']:.4f}  final {act[-1]:.4f} pred {pred[-1]:.4f}")
        report[opt] = dict(params=[float(x) for x in params], runs=per_run,
                           n_near_optimal=len(F.near_optimal(ms)))

    print("\n== held-out PoLoRA cosine runs at shorter horizons (not in the fit)")
    report["heldout"] = {}
    for r in held:
        pred, act = final_pred(fits["PoLoRA"], r["S"]), r["eval"][max(r["eval"])]
        report["heldout"][r["tag"]] = dict(pred=pred, actual=act)
        print(f"  {r['tag']:<28} final {act:.4f} pred {pred:.4f}  err {pred - act:+.4f}")

    print("\n== best schedule at 9000 steps (peak within the tried lr range)")
    best = {}
    for opt, rs in runs.items():
        peaks = peak_grid(rs, RATE[opt])
        L, sched = best_schedule(fits[opt], T, peaks)
        best[opt] = (L, sched)
        Lc = min(final_pred(fits[opt], np.full(T, p)) for p in peaks)
        Lcos = min(final_pred(fits[opt], cosine_eta(p, T)) for p in peaks)
        print(f"  {opt:<7} constant {Lc:.4f}  cosine {Lcos:.4f}  best WSD {L:.4f} via {sched}")
        report[opt]["pred_best"] = dict(constant=Lc, cosine=Lcos, best=L, schedule=list(map(str, sched)))

    target = best["Adam"][0]
    peaks = peak_grid(runs["PoLoRA"], RATE["PoLoRA"])
    cross = None
    for n in range(3000, T + 1, 250):
        if best_schedule(fits["PoLoRA"], n, peaks)[0] <= target:
            cross = n
            break
    sp = T / cross if cross else float("nan")
    print(f"\n== predicted speedup under each optimizer's best schedule: Adam best {target:.4f} at {T}; "
          f"PoLoRA reaches it at N={cross} -> {sp:.2f}x")
    report["speedup_best_schedule"] = dict(adam_target=target, polora_steps=cross, speedup=sp)
    (OUT / "fit.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"wrote {OUT / 'fit.json'}")


if __name__ == "__main__":
    main()
