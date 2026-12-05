"""Oracle upper bound on r-side (rank-side) preconditioning of DiMuon under the merged Frobenius rule, at the sweep-G
setting (m=128 a=1.5 beta=0.15 N=144000, all eager, beta1 0.9, seeds 0-2, B 16 / 128, linear decay to 0).

Arms (lora_teacher_ce_batched.ORACLE_VARIANTS; math in scripts/toy/ce_rside_oracle.py): per pair and step the DiMuon
directions Dh, Eh (unit Frobenius) are reshaped by a transform chosen from the population gradient and exact
Gauss-Newton of the CE objective in the merged weights (fresh 65536-example sample per step, exact soft labels),
then the merged rule sets ||U||_F = lr_t:
  dimuon_rsideoracle_mfro     dA = -X Dh, dB = -Eh Y, X, Y general r x r: Newton minimiser of q, rescaled (spec)
  dimuon_rsideoracletr_mfro   same family, minimiser of q at the applied size ||U|| = lr_t (stronger bound)
  dimuon_dsideoracle_mfro     control: dA = -Dh diag(x), dB = -diag(y) Eh (diagonal d side; sampled-label Fisher)
  dimuon_dsideoracletr_mfro   control at the applied size
  dimuon_scalaroracle_mfro    X = Y = c I: after the merged rule = the base step with the sign of c*
dimuon_mfro tuned finals are reused from radius_runs_G.jsonl.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_rside_oracle.py cells <cells.jsonl> [extend] [arm,...]
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_rside_oracle.py summary "<gpu>" > results/lora_teacher_ce/rside_oracle_summary.txt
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
RUN_GLOB = os.path.join(RES, "rside_oracle_runs*.jsonl")
m_, a_, b_ = 128, 1.5, 0.15
N = 144000
SEEDS = (0, 1, 2)
BS = (16, 128)
REF = "dimuon_mfro"
NEW = ("dimuon_rsideoracle_mfro", "dimuon_dsideoracle_mfro", "dimuon_rsideoracletr_mfro", "dimuon_dsideoracletr_mfro",
       "dimuon_scalaroracle_mfro")
HALF = dict(dimuon_scalaroracle_mfro=1)    # initial grid: lr*(dimuon_mfro, B) x quarter-decades -HALF..+HALF
HALF_DEFAULT = 2
ARMS = (REF,) + NEW
BASE = dict(m=m_, a=a_, beta=b_, N=N, step_compile=False)
PAIRS = (("newton", "dimuon_rsideoracle_mfro", "dimuon_dsideoracle_mfro"),
         ("tr", "dimuon_rsideoracletr_mfro", "dimuon_dsideoracletr_mfro"))

PREREG = """# Pre-registered reading (written in the driver before any oracle run; per oracle mode, newton = the spec's
#   'solve, then rescale', tr = 'best at the applied size'):
#   d_X(B) = L*(X, B) - L*(dimuon_mfro, B), paired per seed, each arm at its own lr* (bracketed: strictly inside).
#   (R-out)    r side ruled out (in this toy) iff d_rside(B) > -2 SE at BOTH B, AND the d-side control gains,
#              d_dside(B) < -2 SE, at >= 1 B (the oracle machinery can find gains).
#   (No-power) d_rside > -2 SE at both B and d_dside > -2 SE at both B -> 'oracle has no power'; nothing ruled out.
#   (R-gain)   d_rside(B) < -2 SE at some B -> r-side headroom exists; its size there is bounded by this oracle's d
#              (an oracle no real optimizer matches), to be compared with the d-side's.
#   An arm whose lr* is at a grid edge is reported as EDGE and its d as a bound, not a result."""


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


def cells(path, extend=False, arms=NEW):
    """Initial grids (extend=False), or two more quarter-decades past the edge for every (arm, B) whose 3-seed optimum
    is at a grid end (extend=True)."""
    out = []
    tg = ms.tune([r for r in g_rows() if r["opt"] == REF])
    if not extend:
        for op in arms:
            for B in BS:
                for l in rd.grid(tg[(REF, 0.9, B)]["lr"], half=HALF.get(op, HALF_DEFAULT)):
                    out += [dict(BASE, opt=op, B=B, lr=l, seed=s) for s in SEEDS]
    else:
        tn = ms.tune([r for r in new_rows() if r["opt"] in arms])
        for op in arms:
            if op == "dimuon_scalaroracle_mfro":
                continue                                   # identity check, not a tuned arm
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
    print(f"# Oracle r-side / d-side reshaping of DiMuon + merged Frobenius rule at m={m_} a={a_} beta={b_} N={N} "
          f"(T = 9000 / 1125 at B16 / B128), linear decay to 0, all eager, beta1 0.9, seeds 0-2, GPU {gpu}.")
    print(f"# Runs: {RUN_GLOB}; reused dimuon_mfro tuned finals: {G_RUNS}.")
    print("# Code: scripts/toy/ce_rside_oracle.py (systems, solver, OracleHook); scripts/toy/lora_teacher_ce_batched.py "
          "(ORACLE_VARIANTS, _dimuon_mfro dir_hook); this driver (cells / summary); tests/test_ce_rside_oracle.py.")
    print("# Oracle: population gradient and Gauss-Newton of E_x E_{y~p*} CE w.r.t. the merged weight from a fresh "
          "65536-example sample per step (exact soft labels p*; no closed form over x), r side exact GN, d side the "
          "sampled-label Fisher (2 labels per x); float64 solve, damping 1e-6 tr(H) centred at the base shape.")
    print("# Regenerate: PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_rside_oracle.py summary \"<gpu>\"")
    print(PREREG)
    print("# Definitions. L*(arm, B) = 3-seed-mean final held-out KL at the arm's best grid lr (ce_momentum_summary.tune);"
          " +- = seed SE. d = paired-per-seed difference of finals vs dimuon_mfro, each arm at its own lr*, +- = SE of the"
          " 3 paired differences; z = mean / SE. ok = lr* strictly inside the grid, EDGE = at a grid end.")
    src = [r for r in G if r["opt"] == REF] + [r for r in R if r["opt"] in NEW]
    tt = ms.tune(src)
    fin = {(r["opt"], r["B"], r["lr"], r["seed"]): (r["final"] if r["final"] is not None else math.inf) for r in src}

    def per_seed(op, B, lr=None):
        lr = tt[(op, 0.9, B)]["lr"] if lr is None else lr
        return np.array([fin[(op, B, lr, s)] for s in SEEDS])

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
        print(f"{op:26s} " + "   ".join(parts))

    print("\n## Paired difference vs dimuon_mfro: d = L*(arm) - L*(dimuon_mfro) per seed (< 0 = arm better)")
    dd = {}
    for op in NEW:
        parts = []
        for B in BS:
            try:
                d = per_seed(op, B) - per_seed(REF, B)
            except KeyError:
                parts.append(f"B{B} n/a")
                continue
            z = d.mean() / se(d) if se(d) > 0 else float("nan")
            dd[(op, B)] = (d.mean(), se(d), tt[(op, 0.9, B)]["bracketed"])
            parts.append(f"B{B} d {d.mean():+.5f}+-{se(d):.5f} (z {z:+.1f}, rel {100 * d.mean() / per_seed(REF, B).mean():+.2f}%)"
                         f"{'' if tt[(op, 0.9, B)]['bracketed'] else ' [EDGE: bound]'}")
        print(f"{op:26s} " + "   ".join(parts))
    # scalar oracle at dimuon_mfro's own lr: identity check (base step unless c* < 0)
    for B in BS:
        l = tt[(REF, 0.9, B)]["lr"]
        try:
            d = per_seed("dimuon_scalaroracle_mfro", B, l) - per_seed(REF, B, l)
            print(f"dimuon_scalaroracle_mfro   B{B} at dimuon_mfro lr* {l:g}: final - dimuon_mfro final per seed "
                  + " ".join(f"{x:+.1e}" for x in d))
        except KeyError:
            pass

    print("\n## Verdict per oracle mode (readings above)")
    for mode, rs, ds in PAIRS:
        if not all((x, B) in dd for x in (rs, ds) for B in BS):
            print(f"{mode}: incomplete")
            continue
        r_gain = [B for B in BS if dd[(rs, B)][0] < -2 * dd[(rs, B)][1]]
        d_gain = [B for B in BS if dd[(ds, B)][0] < -2 * dd[(ds, B)][1]]
        edges = [f"{x}@B{B}" for x in (rs, ds) for B in BS if not dd[(x, B)][2]]
        if r_gain:
            v = f"R-gain at B {r_gain}: r-side headroom exists (bounded by this oracle)"
        elif d_gain:
            v = f"R-out: r side ruled out; d-side control gains at B {d_gain}"
        else:
            v = "No-power: neither the r-side oracle nor the d-side control gains; nothing ruled out"
        print(f"{mode}: {v}" + (f"  (EDGE, read as bounds: {', '.join(edges)})" if edges else ""))

    print("\n## Grid means (3-seed mean final KL per lr; inf = a diverged seed)")
    for op in ARMS:
        for B in BS:
            t = tt.get((op, 0.9, B))
            if t:
                print(f"{op:26s} B{B:<4d} " + "  ".join(f"{l:g}:{m:.5f}" for l, (m, n) in sorted(t["grid"].items())))

    print("\n## Per-step oracle diagnostics at each arm's lr* (probes every T/100 steps, both pairs, 3 seeds). All q are the"
          " pair's local quadratic model of the population loss, q(U) = <g, -U> + U^T GN U / 2, at the step's state.")
    print("#   q_base = q of the base (DiMuon, unit-Fro, merged rule) step at the applied size lr_t; q_app = q of the arm's"
          " applied step (newton: rescaled Newton; tr: TR; scalar: +-base); gain = (q_base - q_app) / |q_base| "
          "(> 0: oracle step better in the model); q_tr / q_nr = TR / rescaled-Newton q at the same size (diagnostic for"
          " every arm); sizeN = ||U_newton|| / lr_t; cos = U-space cosine of the applied step with the base; flip = "
          "fraction of probes with c* < 0 (base step uphill in the model); sum_dq = T x mean(q_app - q_base), the "
          "one-step model's total predicted change over the run (both pairs summed).")
    for op in NEW:
        for B in BS:
            t = tt.get((op, 0.9, B))
            if t is None:
                continue
            rows = [r for r in R if r["opt"] == op and r["B"] == B and r["lr"] == t["lr"]]
            P = [p for r in rows for p in r.get("probes", []) if p["kind"] == "oracle"]
            if not P:
                continue
            mode, kind = P[0]["mode"], P[0]["oracle"]
            app = "q_tr" if (mode == "tr" and kind != "scalar") else "q_newton_resc"
            if kind == "scalar":
                qa = np.array([p["q_base"] if p["c_star"] >= 0 else qneg(p) for p in P])
            else:
                qa = np.array([p[app] for p in P])
            qb = np.array([p["q_base"] for p in P])
            gain = (qb - qa) / np.abs(qb)
            gtr = (qb - np.array([p["q_tr"] for p in P])) / np.abs(qb)
            gnr = (qb - np.array([p["q_newton_resc"] for p in P])) / np.abs(qb)
            cosk = "cos_tr" if app == "q_tr" else "cos_newton"
            T = rows[0]["T"]
            sum_dq = 2 * T * float(np.mean(qa - qb))
            print(f"{op:26s} B{B:<4d} lr* {t['lr']:g} (n {len(P)}): median q_base {np.median(qb):+.3e}  "
                  f"median gain {np.median(gain):+.3f} [IQR {np.percentile(gain, 25):+.3f}..{np.percentile(gain, 75):+.3f}]"
                  f"  gain_tr {np.median(gtr):+.3f}  gain_nr {np.median(gnr):+.3f}  sizeN {np.median([p['size_newton'] for p in P]):.3g}"
                  f"  cos {np.median([p[cosk] for p in P]):.3f}  flip {np.mean([p['c_star'] < 0 for p in P]):.3f}"
                  f"  sum_dq {sum_dq:+.2e}")
            for sl in ("m1", "m2"):
                Q = [p for p in P if p["slot"] == sl]
                qb_ = np.array([p["q_base"] for p in Q])
                ga = (qb_ - np.array([p[app] if kind != "scalar" else p["q_base"] for p in Q])) / np.abs(qb_)
                print(f"     {sl}: median gain {np.median(ga):+.3f}  gain_tr {np.median((qb_ - np.array([p['q_tr'] for p in Q])) / np.abs(qb_)):+.3f}"
                      f"  q_base<0 frac {np.mean(qb_ < 0):.2f}  lam_rel max {max(p['lam_rel'] for p in Q):.1e}")


def qneg(p):
    """q of the negated base step at the same size: q(-u) = -lin + quad, q(u) = lin_q + quad with lin_q = -lin_base."""
    quad = p["q_base"] + p["lin_base"]
    return p["lin_base"] + quad


def main():
    if sys.argv[1] == "cells":
        ext = len(sys.argv) > 3 and sys.argv[3] == "extend"
        rest = sys.argv[4 if ext else 3:]
        arms = tuple(rest[0].split(",")) if rest else NEW
        cells(sys.argv[2], extend=ext, arms=arms)
    else:
        summary(sys.argv[2])


if __name__ == "__main__":
    main()
