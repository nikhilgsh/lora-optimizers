"""Sweep I at the sweep-G setting (m=128 a=1.5 beta=0.15), merged-Frobenius arms only (nys_mfro, polora_mfro,
dimuon_mfro: one magnitude rule, only the direction differs), eager, beta1 0.9. Why does the stronger preconditioner
not win at large batch? Three tests:
  I-sched   B {16, 128}, N = 144000, schedules linear (sweep G rows), constant, WSD (10% final linear decay); 3 seeds.
  I-horizon B {16 .. 512} x N {36k, 72k, 144k, 288k}, 2 seeds, tokens-to-target and critical batch.
  I-sharp   tuned B16 / B128 runs of nys_mfro and dimuon_mfro (sweep-G tuned lr), 3 seeds, c_crit and the curvature
            along the step every T/20 (lora_teacher_ce_batched.sharp_record).

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius_I.py cells <dir>      # I_sched / I_hor / I_sharp
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius_I.py summary "<gpu>" > results/lora_teacher_ce/radius_I_summary.txt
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
m_, a_, b_ = 128, 1.5, 0.15
ARMS = ("nys_mfro", "polora_mfro", "dimuon_mfro")
HOR_B = (16, 32, 64, 128, 256, 512)
HOR_N = (36000, 72000, 144000, 288000)
N0 = 144000

PREREG = """# Pre-registered readings (written and committed before any I run):
#   I-sched: gap = L*(nys_mfro) - L*(dimuon_mfro), tuned per schedule, paired over seeds, at B128.
#     If nys wins (gap < 0, beyond 2 SE) at B128 under constant lr or at the WSD pre-decay point but not after the decay
#     (final linear / WSD), the decay erases the gain. If nys does not win at B128 under any schedule, it is not a
#     schedule issue.
#   I-horizon: tokens-to-target T(B) per optimizer for L_target = L*(dimuon_mfro, B16) at N = 72k, 144k, 288k (tuned
#     per (opt, B, N)); critical batch B_crit = the B where T(B) first reaches 2 x T(16) (log-linear interpolation in B).
#     If B_crit(nys_mfro) > B_crit(dimuon_mfro), the NQM's claim holds in its own metric and the fixed-token final-loss
#     metric hides it.
#   I-sharp: if at B128 nys_mfro sits at the stability edge (c_crit ~ 1-2) through the decay while dimuon_mfro does
#     not, stability limits nys's lr at large batch."""


def load(path_glob):
    rows = []
    for p in sorted(glob.glob(path_glob)):
        for line in open(p):
            d = json.loads(line)
            if "knobs" in d:
                d.setdefault("beta1", 0.9)
                rows.append(d)
    return rows


def g_tuned():
    rows = [r for r in load(G_RUNS) if (r["m"], r["knobs"]["a"], r["knobs"]["beta"]) == (m_, a_, b_)]
    return ms.tune([r for r in rows if r["beta1"] == 0.9]), rows


def cells(d):
    tg, _ = g_tuned()
    os.makedirs(d, exist_ok=True)
    base = dict(m=m_, a=a_, beta=b_)
    sched, hor, sharp = [], [], []
    for op in ARMS:
        for B in (16, 128):
            lr = tg[(op, 0.9, B)]["lr"]
            for sc, c in (("constant", lr * 0.6), ("wsd", lr)):
                for l in rd.grid(c, half=4):
                    for s in (0, 1, 2):
                        sched.append(dict(base, opt=op, B=B, lr=l, seed=s, N=N0, schedule=sc, wsd_frac=0.1))
        l16, l128 = tg[(op, 0.9, 16)]["eta_star"], tg[(op, 0.9, 128)]["eta_star"]
        x = math.log(l128 / l16) / math.log(8)
        for B in HOR_B:
            for N in HOR_N:
                c = l16 * (B / 16) ** x * (N / N0) ** -0.35
                for l in rd.grid(c):
                    for s in (0, 1):
                        hor.append(dict(base, opt=op, B=B, lr=l, seed=s, N=N))
    for op in ("nys_mfro", "dimuon_mfro"):
        for B in (16, 128):
            for s in (0, 1, 2):
                sharp.append(dict(base, opt=op, B=B, lr=tg[(op, 0.9, B)]["lr"], seed=s, N=N0,
                                  sharp_fracs=[i / 20 for i in range(1, 21)]))
    for name, cs in (("I_sched", sched), ("I_hor", hor), ("I_sharp", sharp)):
        with open(os.path.join(d, name + ".jsonl"), "w") as f:
            for c in cs:
                f.write(json.dumps(c) + "\n")
        print(name, len(cs))


def kl_at(r, frac):
    return {p[0]: p[1] for p in r["curve"]}[int(round(r["T"] * frac))]


def tune_on(rows, key):
    """ms.tune on a derived per-run value (key(row) replaces final)."""
    rr = []
    for r in rows:
        v = key(r) if r["final"] is not None else None
        rr.append(dict(r, final=v))
    return ms.tune(rr)


def paired(tt, o1, o2, B, beta1=0.9):
    t1, t2 = tt.get((o1, beta1, B)), tt.get((o2, beta1, B))
    if not (t1 and t2):
        return None
    s_ = sorted(set(t1["per_seed"]) & set(t2["per_seed"]))
    d = [t1["per_seed"][s] - t2["per_seed"][s] for s in s_]
    br = t1["bracketed"] and t2["bracketed"]
    return float(np.mean(d)), ms.sd(d) / math.sqrt(len(d)), br


def fmt(p):
    return "n/a" if p is None else f"{p[0]:+.4f}±{p[1]:.4f}{'' if p[2] else '*'}"


def summary(gpu):
    print(f"# CE toy sweep I at m={m_} a={a_} beta={b_}, merged-Frobenius arms {ARMS}, all eager, beta1 0.9, GPU {gpu}.\n"
          f"# Runs: {RES}/radius_I_runs*.jsonl; linear-schedule reference = sweep G ({G_RUNS}). * = an lr* at a grid edge "
          f"(the number is a bound).\n# Regenerate: PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius_I.py "
          f"summary \"<gpu>\"")
    print(PREREG)
    I = load(os.path.join(RES, "radius_I_runs*.jsonl"))
    _, grows = g_tuned()
    # ---------------- I-sched
    print("\n## I-sched (N = 144000, 3 seeds): tuned L* per arm and schedule, and the paired gap nys_mfro - dimuon_mfro")
    sch = {"linear": [r for r in grows if r["opt"] in ARMS and r["beta1"] == 0.9],
           "constant": [r for r in I if r["knobs"].get("schedule") == "constant" and r["knobs"]["N"] == N0],
           "wsd": [r for r in I if r["knobs"].get("schedule") == "wsd" and r["knobs"]["N"] == N0]}
    tts = {k: ms.tune(v) for k, v in sch.items()}
    # up to 0.9 T a WSD run IS the constant-lr run at the same lr (identical lr sequence), so the pre-decay point is
    # tuned on the union of WSD rows and constant rows (WSD row kept where both exist at the same (opt, B, lr, seed))
    have = {(r["opt"], r["B"], r["lr"], r["seed"]) for r in sch["wsd"]}
    pre = sch["wsd"] + [r for r in sch["constant"] if (r["opt"], r["B"], r["lr"], r["seed"]) not in have]
    tts["wsd pre-decay (0.9 T)"] = tune_on(pre, lambda r: kl_at(r, 0.9))
    for name, tt in tts.items():
        parts = []
        for B in (16, 128):
            parts.append(f"B{B} " + "  ".join(f"{op} {tt[(op, 0.9, B)]['best']:.4f}@{tt[(op, 0.9, B)]['lr']:g}"
                                              f"{'' if tt[(op, 0.9, B)]['bracketed'] else '*'}"
                                              for op in ARMS if (op, 0.9, B) in tt))
        print(f"{name:22s} " + "   ".join(parts))
        print(f"{'':22s} gap nys-dimuon: B16 {fmt(paired(tt, 'nys_mfro', 'dimuon_mfro', 16))}  "
              f"B128 {fmt(paired(tt, 'nys_mfro', 'dimuon_mfro', 128))}   polora-dimuon: B128 "
              f"{fmt(paired(tt, 'polora_mfro', 'dimuon_mfro', 128))}")
    # ---------------- I-horizon
    print("\n## I-horizon (2 seeds): tuned L*(N) per (arm, B); tokens-to-target N(L_target) by log-log interpolation"
          " between adjacent N (> 288k = not reached: bound); B_crit = B where N(L) first reaches 2 x N_16(L)")
    hor = [r for r in I if r["knobs"].get("schedule", "linear") == "linear" and r["seed"] in (0, 1)]
    L = {}
    edges = 0
    groups = collections.defaultdict(list)
    for r in hor:
        groups[(r["opt"], r["B"], r["knobs"]["N"])].append(r)
    for (op, B, N), rows in sorted(groups.items()):
        t = ms.tune(rows).get((op, 0.9, B))
        if t and all(k in t["per_seed"] for k in (0, 1)):
            L[(op, B, N)] = (t["best"], t["bracketed"])
            edges += not t["bracketed"]
    print(f"# tuned (arm, B, N) points: {len(L)}, at a grid edge: {edges}")
    for op in ARMS:
        for B in HOR_B:
            print(f"{op:12s} B={B:3d} " + "  ".join(
                f"N{N // 1000}k {L[(op, B, N)][0]:.4f}{'' if L[(op, B, N)][1] else '*'}" if (op, B, N) in L
                else f"N{N // 1000}k n/a" for N in HOR_N))

    def tokens(op, B, target):
        pts = [(N, L[(op, B, N)][0]) for N in HOR_N if (op, B, N) in L]
        for (N1, L1), (N2, L2) in zip(pts, pts[1:]):
            if L1 >= target >= L2 and L1 > L2:
                f = (math.log(L1) - math.log(target)) / (math.log(L1) - math.log(L2))
                return math.exp(math.log(N1) + f * (math.log(N2) - math.log(N1))), True
        if pts and pts[0][1] <= target:
            return pts[0][0], False                    # reached already at the smallest N: upper bound
        return float("inf"), False

    for Nt in (72000, 144000, 288000):
        if ("dimuon_mfro", 16, Nt) not in L:
            continue
        target = L[("dimuon_mfro", 16, Nt)][0]
        print(f"\n# target L = L*(dimuon_mfro, B16, N={Nt // 1000}k) = {target:.4f}: tokens-to-target (sequences, k) per B;"
              " B_crit")
        for op in ARMS:
            tk = {B: tokens(op, B, target) for B in HOR_B}
            t16 = tk[16][0]
            bc = "n/a"
            if math.isfinite(t16):
                prev = (16, 1.0)
                for B in HOR_B[1:]:
                    if not math.isfinite(tk[B][0]):          # target not reached within the N grid: ratio unknown
                        bc = f"undetermined (target not reached by N={HOR_N[-1] // 1000}k at B{B})"
                        break
                    rr = tk[B][0] / t16
                    if rr >= 2:
                        r0 = prev[1]
                        f = (math.log(2) - math.log(r0)) / (math.log(rr) - math.log(r0))
                        bc = f"{math.exp(math.log(prev[0]) + f * (math.log(B) - math.log(prev[0]))):.0f}"
                        break
                    prev = (B, rr)
                else:
                    bc = f"> {HOR_B[-1]}"
            print(f"{op:12s} " + "  ".join(
                f"B{B} {tk[B][0] / 1000:.0f}k{'' if tk[B][1] else '?'}" if math.isfinite(tk[B][0]) else f"B{B} >288k"
                for B in HOR_B) + f"   B_crit {bc}")
    # ---------------- I-sharp
    print("\n## I-sharp (N = 144000, sweep-G tuned lr, 3 seeds; mean over seeds): c_crit = smallest multiple c of the applied"
          " step with held-out KL(theta + c D) > KL(theta); h = curvature along D from a quadratic fit at c in {0,..,2};"
          " edge = 2 / c_opt (c_opt = -g/h; edge 1 = the applied step sits at the quadratic stability edge)")
    sh = [r for r in I if any(p["kind"] == "sharp" for p in r.get("probes", []))]
    for op in ("nys_mfro", "dimuon_mfro"):
        for B in (16, 128):
            rows = [r for r in sh if r["opt"] == op and r["B"] == B]
            if not rows:
                continue
            by = collections.defaultdict(list)
            for r in rows:
                for p in r["probes"]:
                    if p["kind"] == "sharp":
                        by[round(p["frac"], 2)].append(p)
            print(f"{op:12s} B={B:3d} lr={rows[0]['lr']:g}: " + "  ".join(
                f"f{f:.2f} c_crit {np.mean([p['c_crit'] for p in by[f]]):.2f} edge {np.mean([p['edge'] for p in by[f]]):.2f}"
                for f in (0.1, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0) if f in by))


def edge_cells(out_path):
    """One more quarter-decade lr past the edge for every (opt, B, N, schedule) group whose seed-mean optimum sits at a
    grid edge (all seeds of that group), for the I rows."""
    I = load(os.path.join(RES, "radius_I_runs*.jsonl"))
    groups = collections.defaultdict(list)
    for r in I:
        groups[(r["opt"], r["B"], r["knobs"]["N"], r["knobs"].get("schedule", "linear"))].append(r)
    out = []
    for (op, B, N, sc), rows in groups.items():
        if any(any(p["kind"] == "sharp" for p in r.get("probes", [])) for r in rows):
            continue                                   # I-sharp cells are single-lr by design
        t = ms.tune(rows).get((op, 0.9, B))
        if t is None or t["bracketed"]:
            continue
        lrs = sorted(t["grid"])
        k = round(4 * math.log10(t["lr"])) + (-1 if t["lr"] == lrs[0] else 1)
        new = rd.snap(10 ** (k / 4))
        for sd in sorted({r["seed"] for r in rows}):
            c = dict(opt=op, B=B, m=m_, a=a_, beta=b_, lr=new, seed=sd, N=N)
            if sc != "linear":
                c.update(schedule=sc, wsd_frac=0.1)
            out.append(c)
    with open(out_path, "w") as f:
        for c in out:
            f.write(json.dumps(c) + "\n")
    print(f"edge: {len(out)} cells")


if __name__ == "__main__":
    if sys.argv[1] == "cells":
        cells(sys.argv[2])
    elif sys.argv[1] == "edge":
        edge_cells(sys.argv[2])
    else:
        summary(sys.argv[2])
