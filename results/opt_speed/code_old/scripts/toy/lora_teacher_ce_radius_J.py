"""Sweep J at the sweep-G setting (m=128 a=1.5 beta=0.15, N0 = 144000), eager, seeds 0-2: is the stronger
preconditioner's constant-lr gain (sweep I-sched) variance (removed by the decay) or bias (should survive it)?

From the tuned constant-lr run of each arm (I-sched; standard nys at B128 tuned here in phase 1), checkpoints at
f in {0.5, 0.9} of T0 = N0 / B are drained at lr/10 and lr/30 for an extra 0.1 T0 or 0.3 T0 steps on continued
(fresh, never-seen) samples of the cell's own stream (runner schedule "drain"; T_ref pinned to N0 / 16 so the Nystrom
refresh period matches the constant-lr run). L(checkpoint) is the drain cell's own eval at the checkpoint step (the
same trajectory as the constant-lr run); L(drained) its final; F = L(checkpoint) - L(drained) (the floor of
docs/notes/toy_models.md §1).

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius_J.py phase1 <out.jsonl>
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius_J.py drains <out.jsonl>
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius_J.py summary "<gpu>" > results/lora_teacher_ce/radius_J_summary.txt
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
m_, a_, b_ = 128, 1.5, 0.15
N0 = 144000
SEEDS = (0, 1, 2)
CKPT = (0.5, 0.9)
DIVS = (10, 30)
EXTRA = (0.1, 0.3)
PAIRS = (("nys_mfro", "dimuon_mfro", (16, 128)), ("nys", "nys_mfro", (128,)))

PREREG = """# Pre-registered readings (written and committed before any J drain run):
#   (J-var)  |drained gap nys_mfro - dimuon_mfro| <= 0.0003 while the checkpoint gap is about -0.0016 -> the
#            constant-lr gain is variance (noise floor), and the decay is what equalizes it.
#   (J-bias) the drained gap stays <= -0.001 -> the gain is bias (flat-direction progress), so the linear decay is
#            losing a real bias gain (then: why does the decay throw away bias progress?).
#   Read at the largest drain budget (0.3 T0) and both drain lrs; the trend with budget (0.1 -> 0.3 T0) says whether
#   the drained gap is still moving."""


def load(pattern):
    rows = []
    for p in sorted(glob.glob(os.path.join(RES, pattern))):
        for line in open(p):
            d = json.loads(line)
            if "knobs" in d:
                d.setdefault("beta1", 0.9)
                rows.append(d)
    return rows


def constant_lrs():
    """Tuned constant-lr lr per (opt, B): I-sched constant rows (mfro arms), J phase-1 rows (standard nys, B128)."""
    rows = [r for r in load("radius_I_runs*.jsonl") if r["knobs"].get("schedule") == "constant"]
    rows += [r for r in load("radius_J_runs*.jsonl") if r["knobs"].get("schedule") == "constant"]
    tt = ms.tune(rows)
    return {(op, B): (t["lr"], t["bracketed"]) for (op, _, B), t in tt.items()}


def phase1(out):
    base = dict(m=m_, a=a_, beta=b_, N=N0, schedule="constant")
    with open(out, "w") as f:
        for l in rd.grid(0.055):                       # nys_mfro / dimuon_mfro constant lr* = 0.1 x their linear lr*
            for s in SEEDS:
                f.write(json.dumps(dict(base, opt="nys", B=128, lr=l, seed=s)) + "\n")


def drains(out):
    lrs = constant_lrs()
    n = 0
    with open(out, "w") as f:
        for o1, o2, Bs in PAIRS:
            for op in (o1, o2):
                for B in Bs:
                    lr, br = lrs[(op, B)]
                    assert br, f"constant-lr optimum of {op} B{B} is at a grid edge"
                    T0 = N0 // B
                    for fc in CKPT:
                        for div in DIVS:
                            for ex in EXTRA:
                                t0, extra = int(round(fc * T0)), int(round(ex * T0))
                                for s in SEEDS:
                                    f.write(json.dumps(dict(opt=op, B=B, m=m_, a=a_, beta=b_, lr=lr, seed=s,
                                                            N=B * (t0 + extra), T_ref=N0 // 16, schedule="drain",
                                                            drain_t0=t0, drain_div=div, drain_ckpt_frac=fc,
                                                            drain_T0=T0)) + "\n")
                                    n += 1
    print(n)


def summary(gpu):
    print(f"# CE toy sweep J at m={m_} a={a_} beta={b_}, N0 = {N0}, eager, seeds {SEEDS}, GPU {gpu}.\n# Runs: {RES}/"
          "radius_J_runs*.jsonl (phase-1 standard-nys constant-lr grid at B128 and the drain cells); constant-lr lr* "
          "from radius_I_runs_sched.jsonl.\n# Regenerate: PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius_J.py "
          "summary \"<gpu>\"")
    print(PREREG)
    print("# L_ckpt = KL at the checkpoint step f T0 of the constant-lr run; L_dr = KL after the drain (extra x T0 steps at "
          "lr / div); F = L_ckpt - L_dr. Means over seeds; gaps paired per seed (± SE).")
    lrs = constant_lrs()
    print("# constant-lr lr*: " + "  ".join(f"{op} B{B} {lr:g}{'' if br else '*'}" for (op, B), (lr, br) in
                                          sorted(lrs.items()) if op in ("nys", "nys_mfro", "dimuon_mfro")))
    rows = [r for r in load("radius_J_runs*.jsonl") if r["knobs"].get("schedule") == "drain" and r["final"] is not None]
    cell = collections.defaultdict(dict)                 # (op, B, f, div, extra) -> seed -> (L_ckpt, L_dr)
    for r in rows:
        k = r["knobs"]
        t0, T0 = k["drain_t0"], k["drain_T0"]
        Lc = {p[0]: p[1] for p in r["curve"]}[t0]
        ex = round((r["T"] - t0) / T0, 2)
        cell[(r["opt"], r["B"], k["drain_ckpt_frac"], k["drain_div"], ex)][r["seed"]] = (Lc, r["final"])

    def pg(a, b, i):
        s_ = sorted(set(a) & set(b))
        if i == 2:                                     # F = L_ckpt - L_dr
            d = [(a[s][0] - a[s][1]) - (b[s][0] - b[s][1]) for s in s_]
        else:
            d = [a[s][i] - b[s][i] for s in s_]
        return float(np.mean(d)), (ms.sd(d) / math.sqrt(len(d)) if len(d) > 1 else float("nan"))
    for o1, o2, Bs in PAIRS:
        for B in Bs:
            print(f"\n## {o1} vs {o2}, B{B}")
            print("f    div extra | " + f"{o1}: L_ckpt L_dr F | {o2}: L_ckpt L_dr F | gap {o1}-{o2}: ckpt  drained  F")
            for fc in CKPT:
                for div in DIVS:
                    for ex in EXTRA:
                        a, b = cell.get((o1, B, fc, div, ex)), cell.get((o2, B, fc, div, ex))
                        if not (a and b):
                            continue
                        ma = [float(np.mean([v[i] for v in a.values()])) for i in (0, 1)]
                        mb = [float(np.mean([v[i] for v in b.values()])) for i in (0, 1)]
                        gc, gd, gf = pg(a, b, 0), pg(a, b, 1), pg(a, b, 2)
                        print(f"{fc:.1f}  {div:3d} {ex:.1f}   | {ma[0]:.4f} {ma[1]:.4f} {ma[0] - ma[1]:.4f} | {mb[0]:.4f} "
                              f"{mb[1]:.4f} {mb[0] - mb[1]:.4f} | {gc[0]:+.4f}±{gc[1]:.4f}  {gd[0]:+.4f}±{gd[1]:.4f}  "
                              f"{gf[0]:+.4f}±{gf[1]:.4f}")
    print("\n## pre-registered reading (nys_mfro - dimuon_mfro, drain budget 0.3 T0)")
    for B in (16, 128):
        for fc in CKPT:
            for div in DIVS:
                a, b = cell.get(("nys_mfro", B, fc, div, 0.3)), cell.get(("dimuon_mfro", B, fc, div, 0.3))
                if not (a and b):
                    continue
                gc, gd = pg(a, b, 0), pg(a, b, 1)
                v = ("J-var" if abs(gd[0]) <= 0.0003 else "J-bias" if gd[0] <= -0.001 else "between")
                print(f"B{B} f{fc} lr/{div}: checkpoint gap {gc[0]:+.4f}  drained gap {gd[0]:+.4f}±{gd[1]:.4f} -> {v}")


if __name__ == "__main__":
    {"phase1": lambda: phase1(sys.argv[2]), "drains": lambda: drains(sys.argv[2]),
     "summary": lambda: summary(sys.argv[2])}[sys.argv[1]]()
