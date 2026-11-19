"""KFAC rank-side conditioner on DiMuon under the merged Frobenius rule, at the sweep-G setting (m=128 a=1.5 beta=0.15
N=144000, all eager, beta1 0.9, seeds 0-2, B 16 / 128, linear decay to 0).

Arms: dimuon_mfro (sweep G; tuned finals reused from radius_runs_G.jsonl, lr* cells rerun as a reproduction check) and
the KFR variants of lora_teacher_ce_batched.KFR_VARIANTS: D_A <- C_A^-p D_A, D_B <- D_B C_B^-p before the merged rule,
C_A = E[hdot hdotᵀ] (= s² Bᵀ E[delta deltaᵀ] B), C_B = E[h hᵀ] (= A Sigma_x Aᵀ), h = A x, hdot = dL/dh per labelled
example (mean over the step's B*m examples), EMA over steps, trace-relative damping (lora_playground.kfac_rside).
  dimuon_kfr_mfro_p2 / _p4    p = 1/2 / 1/4, delta from the data labels (empirical Fisher)
  dimuon_kfrt_mfro_p2 / _p4   p = 1/2 / 1/4, delta from labels sampled from the model (true Fisher)
Every KFR cell records kappa(C_A), kappa(C_B) (EMA factor, undamped and damped) per module at each eval step.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_kfac_rside.py cells <cells.jsonl> [extend]
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_kfac_rside.py summary "<gpu>" > results/lora_teacher_ce/kfac_rside_summary.txt
"""
import collections
import glob
import json
import math
import os
import sys

import numpy as np

import ce_momentum_summary as ms
import lora_teacher_ce_radius as rd

RES = rd.RES
G_RUNS = os.path.join(RES, "radius_runs_G.jsonl")
RUN_GLOB = os.path.join(RES, "kfac_rside_runs*.jsonl")
m_, a_, b_ = 128, 1.5, 0.15
N = 144000
SEEDS = (0, 1, 2)
BS = (16, 128)
REF = "dimuon_mfro"
NEW = ("dimuon_kfr_mfro_p2", "dimuon_kfr_mfro_p4", "dimuon_kfrt_mfro_p2", "dimuon_kfrt_mfro_p4")
HALF = 3                                   # initial grid: lr*(dimuon_mfro, B) x quarter-decades -3..+3
ARMS = (REF,) + NEW
BASE = dict(m=m_, a=a_, beta=b_, N=N, step_compile=False)

PREREG = """# Pre-registered reading (written before any KFR run):
#   d_X(B) = L*(X, B) - L*(dimuon_mfro, B), paired per seed, each arm at its own lr* (bracketed: optimum strictly
#   inside its grid). (K-win) X helps at B iff d_X(B) < 0 and |d_X(B)| > 2 SE. (K-null) |d_X| < 2 SE at both B for
#   both powers of the empirical-Fisher arm -> the KFAC rank-side conditioner does not help DiMuon under the merged
#   rule at this setting. The true-Fisher arms (kfrt) are read the same way, secondary."""


def _rows(paths):
    out = []
    for p in paths:
        for line in open(p):
            d = json.loads(line)
            if "knobs" in d:
                k = d["knobs"]
                if (d["m"], k["a"], k["beta"], k["N"]) == (m_, a_, b_, N):
                    d.setdefault("beta1", 0.9)
                    if d["beta1"] == 0.9:
                        out.append(d)
    return out


def g_rows():
    return _rows([G_RUNS])


def new_rows():
    return _rows(sorted(glob.glob(RUN_GLOB)))


def cells(path, extend=False):
    """Initial grids + dimuon_mfro lr* reruns (extend=False), or two more quarter-decades past the edge for every new
    (arm, B) whose 3-seed optimum is at a grid end (extend=True)."""
    out = []
    tg = ms.tune([r for r in g_rows() if r["opt"] == REF])
    if not extend:
        for op in NEW:
            for B in BS:
                for l in rd.grid(tg[(REF, 0.9, B)]["lr"], half=HALF):
                    out += [dict(BASE, opt=op, B=B, lr=l, seed=s) for s in SEEDS]
        for B in BS:
            out += [dict(BASE, opt=REF, B=B, lr=tg[(REF, 0.9, B)]["lr"], seed=s) for s in SEEDS]
    else:
        tn = ms.tune([r for r in new_rows() if r["opt"] in NEW])
        for op in NEW:
            for B in BS:
                t = tn.get((op, 0.9, B))
                if t is None or t["bracketed"]:
                    continue
                g_ = sorted(t["grid"])
                up = t["lr"] == g_[-1]
                k = round(4 * math.log10(g_[-1] if up else g_[0]))
                for j in (1, 2):
                    l = rd.snap(10 ** ((k + (j if up else -j)) / 4))
                    out += [dict(BASE, opt=op, B=B, lr=l, seed=s) for s in SEEDS]
    with open(path, "w") as f:
        for c in out:
            f.write(json.dumps(c) + "\n")
    print(f"{len(out)} cells -> {path}")


def se(v):
    return float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")


def summary(gpu):
    G, R = g_rows(), new_rows()
    print(f"# KFAC rank-side conditioner on DiMuon + merged Frobenius rule at m={m_} a={a_} beta={b_} N={N} "
          f"(T = 9000 / 1125 at B16 / B128), linear decay to 0, all eager, beta1 0.9, seeds 0-2, GPU {gpu}.")
    knobs = next((r["knobs"] for r in R if r["opt"] in NEW), {})
    print(f"# KFR: EMA {knobs.get('kfr_ema')}, damping {knobs.get('kfr_damp')} * tr(C)/r; means over the step's B*m "
          f"labelled examples. Runs: {RUN_GLOB}; reused dimuon_mfro tuned finals: {G_RUNS}.")
    print("# Code: scripts/toy/lora_teacher_ce_kfac_rside.py (cells / summary); scripts/toy/lora_teacher_ce_batched.py "
          "(KFR_VARIANTS, _dimuon_mfro kfr_power, kfr_acts, kfr_record); lora_playground/kfac_rside.py; nlalib.spd.")
    print("# Regenerate: PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_kfac_rside.py summary \"<gpu>\"")
    print(PREREG)
    print("# Definitions. L*(arm, B) = 3-seed-mean final held-out KL at the arm's best grid lr (ce_momentum_summary.tune);"
          " +- = seed SE. d = paired-per-seed difference of finals vs dimuon_mfro, each arm at its own lr*, +- = SE of the"
          " 3 paired differences; z = mean / SE. ok = lr* strictly inside the grid, EDGE = at a grid end.")
    src = [r for r in G if r["opt"] == REF] + [r for r in R if r["opt"] in NEW]
    tt = ms.tune(src)
    fin = {(r["opt"], r["B"], r["lr"], r["seed"]): (r["final"] if r["final"] is not None else math.inf) for r in src}

    def per_seed(op, B):
        t = tt[(op, 0.9, B)]
        return np.array([fin[(op, B, t["lr"], s)] for s in SEEDS])

    print("\n## Tuned finals: L*(B) +- seed SE @ lr* (eta* = parabola vertex in ln lr) [grid lo..hi, bracket]")
    for op in ARMS:
        parts = []
        for B in BS:
            t = tt.get((op, 0.9, B))
            if t is None:
                parts.append(f"B{B} n/a")
                continue
            v = per_seed(op, B)
            g_ = sorted(t["grid"])
            parts.append(f"B{B} {v.mean():.5f}+-{se(v):.5f} @{t['lr']:g} (eta* {t['eta_star']:.3g}) "
                         f"[{g_[0]:g}..{g_[-1]:g},{'ok' if t['bracketed'] else 'EDGE'}]")
        print(f"{op:20s} " + "   ".join(parts))

    print("\n## Paired difference vs dimuon_mfro: d = L*(arm) - L*(dimuon_mfro) per seed (< 0 = arm better)")
    verdict = []
    for op in NEW:
        parts = []
        for B in BS:
            try:
                d = per_seed(op, B) - per_seed(REF, B)
            except KeyError:
                parts.append(f"B{B} n/a")
                continue
            z = d.mean() / se(d) if se(d) > 0 else float("nan")
            win = d.mean() < 0 and abs(z) > 2 and tt[(op, 0.9, B)]["bracketed"]
            verdict.append((op, B, win))
            parts.append(f"B{B} d {d.mean():+.5f}+-{se(d):.5f} (z {z:+.1f}, rel {100 * d.mean() / per_seed(REF, B).mean():+.2f}%)"
                         f"{' WIN' if win else ''}")
        print(f"{op:20s} " + "   ".join(parts))
    wins = [f"{op}@B{B}" for op, B, w in verdict if w]
    print(f"# verdict: K-win at {', '.join(wins)}" if wins else "# verdict: no arm beats dimuon_mfro by > 2 SE at either B")

    print("\n## Grid means (3-seed mean final KL per lr; inf = a diverged seed)")
    for op in ARMS:
        for B in BS:
            t = tt.get((op, 0.9, B))
            if t:
                print(f"{op:20s} B{B:<4d} " + "  ".join(f"{l:g}:{m:.5f}" for l, (m, n) in sorted(t["grid"].items())))

    print("\n## Reproduction of the reused sweep-G dimuon_mfro finals by the lr* reruns (current code)")
    gfin = {(r["opt"], r["B"], r["lr"], r["seed"]): r["final"] for r in G}
    for key in sorted({(r["opt"], r["B"], r["lr"]) for r in R if r["opt"] == REF}):
        ds_ = [r["final"] - gfin[key + (r["seed"],)] for r in R
               if (r["opt"], r["B"], r["lr"]) == key and r["final"] is not None and gfin.get(key + (r["seed"],))]
        if ds_:
            print(f"{key[0]:14s} B{key[1]:<4d} lr {key[2]:<6g} final_rerun - final_G per seed "
                  + " ".join(f"{x:+.1e}" for x in ds_))

    print("\n## Condition numbers of the EMA rank-side factors at each arm's lr* (median over 3 seeds), per module "
          "(m1 = d_in -> d_h, m2 = d_h -> V). kappa = lambda_max / lambda_min of C; kd = of C + damp tr(C)/r I (what "
          "the inverse power sees). frac = step / T.")
    for op in NEW:
        for B in BS:
            t = tt.get((op, 0.9, B))
            if t is None:
                continue
            rows = [r for r in R if r["opt"] == op and r["B"] == B and r["lr"] == t["lr"]]
            tr = collections.defaultdict(lambda: collections.defaultdict(list))
            for r in rows:
                for p in r.get("probes", []):
                    if p["kind"] == "kfr":
                        f = round(p["frac"], 4)
                        for k_ in ("kappa_CA", "kappa_CA_damped", "kappa_CB", "kappa_CB_damped"):
                            tr[(p["slot"], f)][k_].append(p[k_])
            fr = sorted({f for _, f in tr})
            if not fr:
                continue
            pick = [fr[0]] + [min(fr, key=lambda f: abs(f - x)) for x in (0.25, 0.5)] + [fr[-1]]
            print(f"{op:20s} B{B:<4d} lr* {t['lr']:g}")
            for sl in ("m1", "m2"):
                for k_, nm in (("kappa_CA", "C_A"), ("kappa_CB", "C_B")):
                    print(f"   {sl} {nm} kappa " + "  ".join(f"{f:.3f}: {np.median(tr[(sl, f)][k_]):.3g}" for f in pick)
                          + "   kd " + "  ".join(f"{np.median(tr[(sl, f)][k_ + '_damped']):.3g}" for f in pick))


def main():
    if sys.argv[1] == "cells":
        cells(sys.argv[2], extend=len(sys.argv) > 3 and sys.argv[3] == "extend")
    else:
        summary(sys.argv[2])


if __name__ == "__main__":
    main()
