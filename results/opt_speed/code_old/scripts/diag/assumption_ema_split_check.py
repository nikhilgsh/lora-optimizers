"""Split/merge check for lora_playground/assumption_ema.py: group sums written by one job (all groups) must equal the
same groups written by separate jobs, and the merged T1 / cross-term analysis must agree.

Usage: python scripts/diag/assumption_ema_split_check.py <dir_single_job> <dir_split_jobs>
Prints the max relative difference per stored field and per merged summary scalar, then SPLIT_MERGE PASS / FAIL.
"""
import sys

import torch

from lora_playground.assumption_ema import _t1_and_cross, load_groups


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-300)).item()


def main():
    d1, d2 = sys.argv[1:3]
    g1, g2 = load_groups(d1), load_groups(d2)
    common = sorted({b["group"] for b in g1} & {b["group"] for b in g2})
    g1 = [b for b in g1 if b["group"] in common]
    g2 = [b for b in g2 if b["group"] in common]
    ok = len(g1) == len(g2) and len(g1) > 0
    print(f"common groups {common}: single={len(g1)} split={len(g2)}")
    worst = {}
    for a, b in zip(g1, g2):
        ok &= a["group"] == b["group"] and a["n"] == b["n"]
        for k in ("Sx", "Sd", "SG"):
            worst[k] = max(worst.get(k, 0.0), max(rel(x, y) for p, q in zip(a[k], b[k]) for x, y in zip(p, q)))
        for k in ("sx2", "sxd", "su2"):
            worst[k] = max(worst.get(k, 0.0), max(abs(x - y) / max(abs(y), 1e-300) for x, y in zip(a[k], b[k])))
    for k, v in worst.items():
        print(f"  stored {k}: max rel diff {v:.3e}")
        ok &= v < 1e-4
    s1, _ = _t1_and_cross(g1, 2000)
    s2, _ = _t1_and_cross(g2, 2000)
    for k in s1:
        if isinstance(s1[k], float):
            r_ = abs(s1[k] - s2[k]) / max(abs(s2[k]), 1e-300)
            print(f"  merged {k}: single={s1[k]:.6g} split={s2[k]:.6g} rel={r_:.2e}")
            ok &= r_ < 1e-3
    print("SPLIT_MERGE PASS" if ok else "SPLIT_MERGE FAIL")


if __name__ == "__main__":
    main()
