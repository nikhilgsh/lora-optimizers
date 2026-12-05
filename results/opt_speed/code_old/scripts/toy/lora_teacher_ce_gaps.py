"""Equal-lr gap opt1 - opt2 (paired by seed) at rec fractions, per (B, lr), from a lora_teacher_ce runs file.

    python scripts/toy/lora_teacher_ce_gaps.py results/lora_teacher_ce/cal_a1.jsonl --opts nys,polora
"""
import argparse
import collections
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--opts", default="nys,polora")
    ap.add_argument("--fracs", default="0.125,0.25,0.5,0.75,1.0")
    a = ap.parse_args()
    o1, o2 = a.opts.split(",")
    fr = [float(x) for x in a.fracs.split(",")]
    R = collections.defaultdict(dict)
    for line in open(a.runs):
        d = json.loads(line)
        if d["opt"] in (o1, o2):
            R[(d["opt"], d["B"], d["lr"])][d["seed"]] = d
    print(f"# {o1} - {o2} at equal lr, seed mean ± sd (paired by seed); ratio = gap(1.0) / gap(0.25)")
    for B in sorted({k[1] for k in R}):
        for lr in sorted({k[2] for k in R if k[1] == B}):
            a1, a2 = R.get((o1, B, lr), {}), R.get((o2, B, lr), {})
            S = sorted(set(a1) & set(a2))
            if not S:
                continue
            T = a1[S[0]]["T"]
            gap = {}
            for f in fr:
                st = int(round(T * f))
                gap[f] = np.array([dict(map(tuple, a1[s]["curve"]))[st] - dict(map(tuple, a2[s]["curve"]))[st] for s in S])
            cells = "  ".join(f"{f}:{g.mean():+.4f}±{(g.std(ddof=1) if len(g) > 1 else 0):.4f}" for f, g in gap.items())
            print(f"B={B:4d} lr={lr:g} n={len(S)}  {cells}  ratio={gap[1.0].mean() / gap[0.25].mean():.2f}")


if __name__ == "__main__":
    main()
