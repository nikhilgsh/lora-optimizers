"""Held-out horizon test, no refitting: score fitted laws on the assumption-test constant-S runs.

Runs (dataset.json rows with source == "assumption_tests"): constant S = 0.036 horizon scan at T = 1000 / 4000
(train_* and cont_* are separate runs of one config) and the 20k-step constant-S long runs, read up to their
current eval (they are still running). Laws and parameters: params["FSL joint" / "M2+M3p joint" /
"M6b joint (crossover clock)"] in fits.json, with each run's rank-specific L_inf and progress scale (every
rank 16/32/64/128/256 has its own, fitted from that rank's training runs; r64's from its 8 constant-lr runs).

    python scripts/analysis/s_loss_horizon_test.py
"""
from __future__ import annotations

import importlib.util
import json
import os

import numpy as np

from lora_playground import s_loss_model as M
from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
OUT = os.path.join(ROOT, "results/s_loss_model")
VARIANTS = ("FSL joint", "M2+M3p joint", "M6b joint (crossover clock)")
_spec = importlib.util.spec_from_file_location("s_loss_dataset", os.path.join(os.path.dirname(__file__), "s_loss_dataset.py"))
DS = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(DS)


def main():
    rows = [r for r in json.load(open(os.path.join(OUT, "dataset.json"))) if r["source"] == "assumption_tests"]
    P = json.load(open(os.path.join(OUT, "fits.json")))["params"]
    res = {}
    print(f"{'run':<34}{'r':>4}{'S':>7}{'last':>7}{'actual':>8}" + "".join(f"{v.split(' ')[0]:>9}" for v in VARIANTS)
          + "   error (pred - actual) at steps 1000/4000/9000/last, per law")
    for r in sorted(rows, key=lambda r: (r["rank"], r["horizon"], r["S"][0], r["run_id"])):
        S = DS.s_per_step(r)
        ks = [k for k in r["eval_steps"] if k >= 500]
        act = np.array([dict(zip(r["eval_steps"], r["eval_loss"]))[k] for k in ks])
        rec = {"steps": ks, "actual": act.tolist(), "rank": r["rank"], "S": r["S"][0], "last_step": ks[-1]}
        errs = {}
        for v in VARIANTS:
            p = P[v]; ranks = p["ranks"]
            pred = M.predict_group(np.array(p["theta"]), len(ranks), ranks.index(r["rank"]), p["law"] if "law" in p
                                   else {"FSL joint": "fsl"}[v], S, ks)
            errs[v] = pred - act
            rec[v] = dict(pred=pred.tolist(), err=errs[v].tolist())
        res[r["run_id"]] = rec
        pick = lambda e: " ".join(f"{e[ks.index(s)]:+.4f}" if s in ks else "   n/a " for s in (1000, 4000, 9000)) + f" {e[-1]:+.4f}"
        print(f"{r['run_id']:<34}{r['rank']:>4}{r['S'][0]:>7.4f}{ks[-1]:>7}{act[-1]:>8.4f}"
              + "".join(f"{act[-1] + errs[v][-1]:>9.4f}" for v in VARIANTS)
              + "   " + " | ".join(pick(errs[v]) for v in VARIANTS))
    with open(os.path.join(OUT, "horizon_test.json"), "w") as fh:
        json.dump(res, fh)
    print("trend: slope of error vs step over evals >= 9000 (per 1000 steps), long runs past 9000")
    for rid, rec in res.items():
        st = np.array(rec["steps"])
        m = st >= 9000
        if m.sum() >= 3:
            print(f"  {rid:<34}" + "  ".join(
                f"{v.split(' ')[0]} {1000 * np.polyfit(st[m], np.array(rec[v]['err'])[m], 1)[0]:+.4f}" for v in VARIANTS))
    print(f"wrote {os.path.join(OUT, 'horizon_test.json')}")


if __name__ == "__main__":
    main()
