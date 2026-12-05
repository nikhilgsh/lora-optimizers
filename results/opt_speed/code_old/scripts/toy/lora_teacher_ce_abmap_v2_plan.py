"""Follow-up cell lists for the abmap v2 map (input of scripts/toy/lora_teacher_ce_batched_list.py), from the rows on
disk (abmap_v2_runs*.jsonl), tuned with lora_teacher_ce_abmap_summary.tune (2-seed mean):
  edge   one more half-decade lr beyond the edge for every (m, a, beta, B, opt) whose N = 64000 optimum sits at a grid
         edge (seeds 0, 1); repeat until none is left.
  slope  N = 128000 for nys and polora at the tuned lr and both neighbours (seeds 0, 1), only once the N = 64000
         optimum is interior, minus cells already on disk.
  bn     the seed-0 cell at the tuned lr (N = 64000, nys and polora) rerun with --bn_fracs 0.25.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_abmap_v2_plan.py edge|slope|bn <out.jsonl> [m filter]
"""
import json
import math
import sys

import lora_teacher_ce_abmap_summary as base
import lora_teacher_ce_abmap_v2_summary as v2

STEP = math.sqrt(10)


def nice(x):
    """Round onto the half-decade grid {1, 3} x 10^k used by the sweep (0.003, 0.01, 0.03, ...)."""
    e = math.floor(math.log10(x) + 1e-9)
    mant = x / 10 ** e
    return float(f"{(1 if mant < 1.7 else 3 if mant < 5.5 else 10) * 10 ** e:.6g}")


def main():
    mode, out = sys.argv[1], sys.argv[2]
    mfilt = int(sys.argv[3]) if len(sys.argv) > 3 else None
    R, _, BN = v2.load()
    cells, have = [], set()
    for (m, a, b, N, op, B), cell in R.items():
        for lr, ss in cell.items():
            for s in ss:
                have.add((m, a, b, N, op, B, lr, s))
    for (m, a, b, N, op, B), cell in sorted(R.items()):
        if N != base.N0 or (mfilt and m != mfilt):
            continue
        t = base.tune(cell)
        lrs = sorted(cell)
        if t is None:
            continue
        common = dict(opt=op, B=B, m=m, a=a, beta=b)
        if mode == "edge" and not t["interior"]:
            lo = t["lr"] == lrs[0]
            new = nice(t["lr"] / STEP if lo else t["lr"] * STEP)
            cells += [dict(common, lr=new, seed=s, N=N) for s in base.SEEDS if (m, a, b, N, op, B, new, s) not in have]
        if mode == "slope" and t["interior"] and op in ("nys", "polora"):
            i = lrs.index(t["lr"])
            for lr in lrs[i - 1:i + 2]:
                cells += [dict(common, lr=lr, seed=s, N=base.N1) for s in base.SEEDS
                          if (m, a, b, base.N1, op, B, lr, s) not in have]
        if mode == "bn" and t["interior"] and op in ("nys", "polora"):
            r = BN.get((m, a, b, op, B))
            if r is None or r["lr"] != t["lr"]:
                cells.append(dict(common, lr=t["lr"], seed=0, N=N, bn_fracs=[0.25]))
    with open(out, "w") as f:
        for c in cells:
            f.write(json.dumps(c) + "\n")
    print(f"{mode}: {len(cells)} cells -> {out}")


if __name__ == "__main__":
    main()
