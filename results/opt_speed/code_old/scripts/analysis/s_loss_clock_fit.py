"""Fit only the low-S progress-clock laws (M6a, M6b) on top of M2+M3p; every other law is read from fits.json.

M6a: v(S) = S (S/(S+S_lo))^a (1 - S/(2 S_m));  M6b: v(S) = S(1 - S/(2 S_m)) above S_c, v(S_c)(S/S_c)^a1 below.
Both keep M2+M3p's noise term (S^(1+p) injection). Warm start: params["M2+M3p joint"] with the new parameters
at their identity values (M6a: a = 0, S_lo = 1e-3; M6b: a1 = 1, S_c = 0.036 and S_c = 1e-3), plus
--n_starts random starts. The new variants' params and per-run predictions are added to fits.json.

    python scripts/analysis/s_loss_clock_fit.py [--n_starts 16] [--n_jobs 20]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time

import numpy as np

from lora_playground import s_loss_model as M

_spec = importlib.util.spec_from_file_location("s_loss_fit", os.path.join(os.path.dirname(__file__), "s_loss_fit.py"))
SF = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(SF)
BASE = "M2+M3p joint"
NEW = {"M6a joint (small-S clock)": ("m6a", [[np.log(1e-3), 0.0]]),
       "M6b joint (crossover clock)": ("m6b", [[np.log(0.036), 1.0], [np.log(1e-3), 1.0]])}


def grp(x):
    if x["family"] == "constS":
        return "constS2000"
    if x["horizon"] in (6000, 7000, 7500, 8000):
        return "T<9000 decay"
    return f"{x['family']}{x['horizon']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_starts", type=int, default=16)
    ap.add_argument("--n_jobs", type=int, default=20)
    args = ap.parse_args()
    rows = SF.load()
    path = os.path.join(SF.OUT, "fits.json")
    fits = json.load(open(path))
    th0 = np.array(fits["params"][BASE]["theta"])
    ranks = fits["params"][BASE]["ranks"]
    gidx = {k: i for i, k in enumerate(ranks)}
    G = [[SF.as_run(r) for r in rows if r["train"] and r["rank"] == k] for k in ranks]
    floor = np.log(0.01)
    byid = {x["run_id"]: x for x in fits["runs"]}
    for name, (law, ident) in NEW.items():
        t0 = time.time()
        th, cost, _, (bl, bh) = M.fit_joint(G, law=law, min_step=SF.MIN_STEP, n_starts=args.n_starts,
                                            n_jobs=args.n_jobs, log_sm_floor=floor,
                                            starts=[np.r_[th0, e] for e in ident])
        ex = SF.extras_report(th, law, bl, bh)
        print(f"{name}: {time.time() - t0:.0f}s cost {cost:.5f} (M2+M3p {fits['params'][BASE]['cost']:.5f}); "
              + "; ".join(f"{k} = {v['value']:.4g} ({'interior' if v['interior'] else 'AT BOUND'} of "
                          f"[{v['bounds'][0]:.3g}, {v['bounds'][1]:.3g}])" for k, v in ex.items()), flush=True)
        fits["params"][name] = dict(law=law, theta=th.tolist(), ranks=ranks, cost=cost, extras=ex,
                                    warm_start=BASE, n_random_starts=args.n_starts)
        for r in rows:
            x = byid[r["run_id"]]
            ks = [k for k in r["eval_steps"] if k >= SF.MIN_STEP]
            p = M.predict_group(th, len(ranks), gidx[r["rank"]], law, r["S_full"], ks) if ks else np.array([])
            act = np.array([r["ev"][k] for k in ks])
            x[name] = dict(eval_steps=ks, pred=p.tolist(), rmse=float(np.sqrt(np.mean((p - act) ** 2))) if ks else None,
                           final_err=float(p[-1] - act[-1]) if ks else None)
        with open(path, "w") as fh:
            json.dump(fits, fh)

    V = [BASE] + list(NEW)
    R = [byid[r["run_id"]] for r in rows]
    tr = {v: np.concatenate([np.array(x[v]["pred"]) - np.array([r["ev"][k] for k in x[v]["eval_steps"]])
                             for x, r in zip(R, rows) if x["train"]]) for v in V}
    H = [x for x in R if not x["train"] and x["complete"]]
    gn = sorted({grp(x) for x in H})
    print("\ntrain RMSE; held-out final-error RMS overall and by group")
    print(f"{'variant':<30}{'train':>8}{'HO all':>8}" + "".join(f"{g:>16}" for g in gn))
    for v in V:
        print(f"{v:<30}{np.sqrt(np.mean(tr[v] ** 2)):>8.4f}{np.sqrt(np.mean([x[v]['final_err'] ** 2 for x in H])):>8.4f}"
              + "".join(f"{np.sqrt(np.mean([x[v]['final_err'] ** 2 for x in H if grp(x) == g])):>16.4f}" for g in gn))
    C = [x for x in R if x["complete"]]
    key = sorted([x for x in C if x["rank"] == 256 and x["horizon"] == 9000 and (
        (x["family"] == "constant" and x["lr"] in (0.03, 0.1)) or (x["family"] == "cosine" and x["lr"] in (0.055, 0.1, 0.17)))],
        key=lambda x: (x["family"], x["lr"]))
    hz = sorted([x for x in C if x["rank"] == 256 and x["family"] == "cosine" and x["lr"] == 0.1], key=lambda x: x["horizon"])
    prs = sorted([(a, b) for a in H for b in H if a["family"] == "lin0" and b["family"] == "cosine" and a["rank"] == b["rank"]
                  and a["horizon"] == b["horizon"] and a["lr"] == b["lr"]], key=lambda ab: ab[0]["lr"])
    print("\nkey test r256 N=9000 (" + ", ".join(f"{x['family'][:3]} {x['lr']:g}" for x in key) + "); cosine lr 0.1 N="
          + "/".join(str(x["horizon"]) for x in hz) + "; T=6000 pair e_lin0 - e_cos at lr " + "/".join(f"{a['lr']:g}" for a, _ in prs))
    for v in V:
        print(f"{v:<30}" + " ".join(f"{x[v]['final_err']:+.4f}" for x in key) + " | "
              + " ".join(f"{x[v]['final_err']:+.4f}" for x in hz) + " | "
              + " ".join(f"{a[v]['final_err'] - b[v]['final_err']:+.4f}" for a, b in prs))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
