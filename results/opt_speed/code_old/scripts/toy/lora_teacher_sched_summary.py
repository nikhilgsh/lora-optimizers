"""Summarize lora_teacher_ce.py runs across lr schedules: tuned loss per (schedule, opt, B) with bracket status,
tuned arm gaps per (B, schedule), and lr exponents per schedule.

Schedules (row key `schedule`; rows without it are linear decay to 0):
  linear     η_t = η0 (1 - t/T)
  const_avg  η_t = η0, reported model = uniform average of the merged deltas B·A over steps (avg_from·T, T];
             const_last = the same runs' last iterate
  inv_t      η_t = η0 / (1 + t/t0), t0 = t0_frac·T

    python scripts/toy/lora_teacher_sched_summary.py --ref results/lora_teacher_ce/cal_a1.jsonl \
        results/lora_teacher_ce/schedules_runs.jsonl
"""
import argparse
import collections
import json
import math

from lora_teacher_summary import parabola_opt

OPTS = ("dimuon", "polora", "nys", "nys_fr")   # nys_fr: nys with refresh period refresh_frac·T (B128 only)
GAPS = (("nys", "polora"), ("nys_fr", "polora"), ("nys", "dimuon"), ("polora", "dimuon"))


def tune(rows, key):
    """{(opt, B): (best seed-mean loss, best lr, parabola eta*, bracketed, grid)} for the loss field `key`."""
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["opt"], r["B"], r["lr"])].append(r.get(key))
    out = {}
    for (o, B) in sorted({(o, B) for o, B, _ in by}):
        grid = {}
        for (o2, B2, lr), v in by.items():
            if (o2, B2) == (o, B):
                ok = [x for x in v if x is not None]
                grid[lr] = (sum(ok) / len(ok) if len(ok) == len(v) else math.inf, len(v))   # any divergence -> inf
        lrs = sorted(grid)
        ys = [grid[l][0] for l in lrs]
        i = min(range(len(ys)), key=lambda k: ys[k])
        fin = [math.log(l) for l, y in zip(lrs, ys) if math.isfinite(y)], [y for y in ys if math.isfinite(y)]
        eta, br = parabola_opt(*fin) if len(fin[0]) >= 3 else (lrs[i], False)
        br = br and 0 < i < len(ys) - 1
        out[(o, B)] = (ys[i], lrs[i], eta, br, grid)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ref", help="linear-decay reference jsonl on other hardware (cal_a1), shown as linear_ref")
    a_ = ap.parse_args()
    rows = [json.loads(l) for f in a_.runs for l in open(f)]
    rows = [r for r in rows if r["opt"] in OPTS]
    tables = {}
    for sch in ("linear", "const_avg", "inv_t"):
        sr = [r for r in rows if r.get("schedule", "linear") == sch]
        if sr:
            tables[sch] = tune(sr, "final")
            if sch == "const_avg":
                tables["const_last"] = tune(sr, "final_iter")
    if a_.ref:
        ref = [json.loads(l) for l in open(a_.ref)]
        tables["linear_ref"] = tune([r for r in ref if r["opt"] in OPTS], "final")
    order = [s for s in ("linear_ref", "linear", "const_avg", "const_last", "inv_t") if s in tables]
    print("# tuned final held-out KL (seed mean) per (schedule, opt, B); * = optimum at grid edge (unbracketed)")
    for s in order:
        for (o, B), (y, lr, eta, br, grid) in sorted(tables[s].items()):
            g = "  ".join(f"{l:g}:{v:.4f}(n{n})" for l, (v, n) in sorted(grid.items()))
            print(f"{s:10s} {o:7s} B={B:4d}  best {y:.4f} @ {lr:g}{'' if br else '*'}  eta*~{eta:.3g}  | {g}")
    print("\n# tuned gaps (loss_arm - loss_ref) per (B, schedule); (u) = an arm's optimum is unbracketed")
    for B in (16, 128):
        for s in order:
            t = tables[s]
            parts = []
            for a, b in GAPS:
                if (a, B) in t and (b, B) in t:
                    u = "" if t[(a, B)][3] and t[(b, B)][3] else "(u)"
                    parts.append(f"{a}-{b} {t[(a, B)][0] - t[(b, B)][0]:+.4f}{u}")
            print(f"B={B:4d} {s:10s} " + "  ".join(parts))
    print("\n# lr exponent between B=16 and B=128: ln(eta*_128/eta*_16)/ln 8 (parabola eta*)")
    for s in order:
        t = tables[s]
        parts = []
        for o in OPTS:
            if (o, 16) in t and (o, 128) in t:
                u = "" if t[(o, 16)][3] and t[(o, 128)][3] else "(u)"
                parts.append(f"{o} {math.log(t[(o, 128)][2] / t[(o, 16)][2]) / math.log(8):.2f}{u}")
        print(f"{s:10s} " + "  ".join(parts))


if __name__ == "__main__":
    main()
