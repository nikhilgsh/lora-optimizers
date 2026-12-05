"""Readout of the S-schedule runs (results/s_sched/<name>_<jobid>.out) against the pre-registered predictions.

Final eval loss at step 4000 (live weights; EMA 0.99 / 0.998 and BEMA from ema_eval events), realized tau = sum S
(S = lr x product_tangent_over_lr_median, or the --cw_step_schedule target), and for round 1 the gate:
    RMS over runs of (predicted diff - actual diff) <= sigma = 0.0017, and the sign of the predicted diff correct
    whenever |actual diff| > sigma; diff = L_run - L_Ref at the same rank on the same GPU class
    (r16: ref_r16, A100; r256 round 1: ref_r256_l40s, L40S).
Predicted diffs: per model, model(run's imposed S) - model(Ref's REALIZED S) (round1_predictions.json stores the
run's L; Ref is re-predicted from its log here by the committed s_sched_design.ref_S).

    python scripts/analysis/s_sched_readout.py
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import re

import numpy as np

from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
OUT = os.path.join(ROOT, "results/s_sched")
_s = importlib.util.spec_from_file_location("d", os.path.join(os.path.dirname(__file__), "s_sched_design.py"))
D = importlib.util.module_from_spec(_s); _s.loader.exec_module(D)


def latest_logs():
    out = {}
    for p in glob.glob(os.path.join(OUT, "*_[0-9]*.out")):
        m = re.match(r"(.+)_(\d+)\.out$", os.path.basename(p))
        if m and (m.group(1) not in out or int(m.group(2)) > out[m.group(1)][0]):
            out[m.group(1)] = (int(m.group(2)), p)
    return {k: v[1] for k, v in out.items()}


def final(path):
    ev, ema = {}, {}
    for line in open(path):
        if '"event": "eval"' in line:
            e = json.loads(line); ev[e["step"]] = e["eval_loss"]
        elif '"event": "ema_eval"' in line:
            e = json.loads(line)
            key = "bema" if e.get("averager") == "bema" else f"ema{e['beta']:g}"
            ema.setdefault(e["step"], {})[key] = e["eval_loss_ema"]
    if D.T not in ev:
        return None
    return dict(L=ev[D.T], **ema.get(D.T, {}), last=max(ev))


def main():
    logs = latest_logs()
    rel = lambda p: os.path.relpath(p, ROOT)
    res = {k: final(p) for k, p in logs.items()}
    print(f"{'run':<16}{'L_T':>8}{'ema.99':>8}{'ema.998':>8}{'bema':>8}")
    for k in sorted(res):
        r = res[k]
        if r:
            print(f"{k:<16}{r['L']:>8.4f}{r.get('ema0.99', np.nan):>8.4f}{r.get('ema0.998', np.nan):>8.4f}"
                  f"{r.get('bema', np.nan):>8.4f}")
    R1 = json.load(open(os.path.join(OUT, "round1_predictions.json")))
    for rk, refname in (("r16", "ref_r16"), ("r256", "ref_r256_l40s")):
        if not res.get(refname):
            print(f"{rk}: {refname} not finished"); continue
        rank = int(rk[1:])
        Sref = D.ref_S(rank, rel(logs[refname]))
        Lref_pred = {m: float(D.predict(Sref, rank, m)[0]) for m in D.MODELS}
        rows = []
        for x in R1["ranks"][rk]["runs"]:
            if res.get(x["name"]):
                act = res[x["name"]]["L"] - res[refname]["L"]
                rows.append((x["name"], act, {m: x["L"][m] - Lref_pred[m] for m in D.MODELS}))
        if not rows:
            continue
        print(f"\n{rk} round 1 vs {refname} (L_ref {res[refname]['L']:.4f}); {len(rows)} runs done")
        for m in D.MODELS:
            e = np.array([r[2][m] - r[1] for r in rows])
            sig = [r for r in rows if abs(r[1]) > D.SIGMA]
            wrong = [r[0] for r in sig if np.sign(r[2][m]) != np.sign(r[1])]
            ok = np.sqrt(np.mean(e ** 2)) <= D.SIGMA and not wrong
            print(f"  {m:<28} RMS(pred-act) {np.sqrt(np.mean(e ** 2)):.4f}  sign wrong {len(wrong)}/{len(sig)}"
                  f"  GATE {'PASS' if ok else 'FAIL'}")
        for n, a, p in rows:
            print(f"   {n:<16} actual {a:+.4f}  pred " + " ".join(f"{v:+.4f}" for v in p.values()))


if __name__ == "__main__":
    main()
