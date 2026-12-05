"""Critical-batch readout for the branched-training runs (cbs2 protocol, docs/notes/critical_batch_dimuon.md).

For each result dir, per k: best final eval loss over the lr multipliers, its multiplier, and whether it sits at an
edge of that k's grid. Delta(k) = best(k) - best(k=1); B* = largest 16k with Delta < 0.005.
Usage: python scripts/cbs2_readout.py results/cbs2_dimuon:r256_lr1e-3 results/cbs2_adamw:r256_lr1e-4
"""
import glob
import json
import re
import sys

THRESH = 0.005


def final_eval(path):
    loss = None
    for line in open(path):
        if line.startswith("{") and '"event": "eval"' in line:
            loss = json.loads(line)["eval_loss"]
    return loss


def readout(d, tag):
    rows = {}
    for f in glob.glob(f"{d}/br_{tag}_k*_m*.log"):
        m = re.search(r"_k(\d+)_m([0-9.]+)\.log$", f)
        k, mult = int(m.group(1)), float(m.group(2))
        loss = final_eval(f)
        if loss is not None:
            rows.setdefault(k, {})[mult] = loss
    return rows


def main():
    for spec in sys.argv[1:]:
        d, tag = spec.split(":")
        rows = readout(d, tag)
        base = min(rows[1].values()) if 1 in rows else None
        print(f"== {d} {tag}")
        bstar = None
        for k in sorted(rows):
            grid = rows[k]
            mult, best = min(grid.items(), key=lambda kv: kv[1])
            ms = sorted(grid)
            edge = "low-edge" if mult == ms[0] else "high-edge" if mult == ms[-1] else "inside"
            delta = best - base if base is not None else float("nan")
            if delta < THRESH and (bstar is None or 16 * k > bstar):
                bstar = 16 * k
            print(f"k={k:2d} B={16*k:3d} n={len(grid)} best={best:.4f} mult={mult:g} ({edge}) delta={delta:+.4f}  "
                  + " ".join(f"{m:g}:{grid[m]:.4f}" for m in ms))
        print(f"B* = {bstar}")


if __name__ == "__main__":
    main()
