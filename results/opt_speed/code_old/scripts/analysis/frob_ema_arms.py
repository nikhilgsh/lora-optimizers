"""Two arms of the loss-vs-step-size curve, measured directly (docs/notes/sstar_rank_invariance.md, sections 2-4).

Reads the logs of constant-step-size runs with a running average of the weights (one JSON event per line):
    eval      : step, eval_loss                       L(S, r)     loss at the iterate
    ema_eval  : step, beta, eval_loss_ema, floor_ema   Lbar(S, r)  loss at the averaged weights;  F = L - Lbar

For each rank, at one step and one averaging coefficient, and for the step sizes S_1 < S_2 < ... present, prints
    nu_k    = ln(F_{k+1} / F_k) / ln(S_{k+1} / S_k)          exponent of the floor in S      (A1: nu = 1)
    beta_k  = -(Lbar_{k+1} - Lbar_k) / ln(S_{k+1} / S_k)     gain per unit ln S              (A2: beta_1 = beta_2)
    dF_k    = (F_{k+1} - F_k) / ln(S_{k+1} / S_k)            floor added per unit ln S       (eq. 1: beta = dF at S*)

Usage: python scripts/analysis/frob_ema_arms.py --dirs results/frob_ema results/frob_ema_l40s [--step 2000] [--ema 0.99]
"""
import argparse
import glob
import json
import math
import os
import re


def read(path):
    ev, em = {}, {}
    for line in open(path):
        if not line.startswith("{"):
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("event") == "eval":
            ev[e["step"]] = e["eval_loss"]
        elif e.get("event") == "ema_eval":
            em[(e["step"], round(float(e["beta"]), 6))] = (e["eval_loss_ema"], e["eval_loss"])
    return ev, em


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--step", type=int, default=2000)
    ap.add_argument("--ema", type=float, default=0.99)
    a = ap.parse_args()
    for d in a.dirs:
        runs = {}
        for p in sorted(glob.glob(os.path.join(d, "r*_S*.log"))):
            m = re.match(r"r(\d+)_S([0-9.]+)\.log", os.path.basename(p))
            ev, em = read(p)
            key = (a.step, round(a.ema, 6))
            if key in em:
                runs.setdefault(int(m.group(1)), {})[float(m.group(2))] = em[key]
        print(f"== {d}   step {a.step}   averaging coefficient {a.ema}   ({sum(len(v) for v in runs.values())} runs)")
        for r in sorted(runs):
            S = sorted(runs[r])
            Lb = [runs[r][s][0] for s in S]; L = [runs[r][s][1] for s in S]; F = [l - lb for l, lb in zip(L, Lb)]
            print(f"r{r:<4d} " + "   ".join(f"S={s:g}: L {l:.4f}  Lbar {lb:.4f}  F {f:.4f}" for s, l, lb, f in zip(S, L, Lb, F)))
            for k in range(len(S) - 1):
                dl = math.log(S[k + 1] / S[k])
                nu = math.log(F[k + 1] / F[k]) / dl if F[k] > 0 and F[k + 1] > 0 else float("nan")
                print(f"      {S[k]:g} -> {S[k + 1]:g}:  nu {nu:5.2f}   beta {-(Lb[k + 1] - Lb[k]) / dl:.4f}   dF/dlnS {(F[k + 1] - F[k]) / dl:.4f}")


if __name__ == "__main__":
    main()
