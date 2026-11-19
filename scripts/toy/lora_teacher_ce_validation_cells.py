"""Cell lists (input of lora_teacher_ce_batched_list.py) for the validation sweeps at the abmap v2 points nearest the
LLM targets: momentum (opts x beta1 {0.5, 0.9} x B x seeds 0-3, N = 64000) and horizon (N in {128k, 256k, 512k} x
seeds 0-2; the N = 64000 arm is the momentum cells' beta1 = 0.9 seeds 0-2). lr grids: 7 quarter-decade points
lr* x 10^{-0.75..+0.75}, lr* = the abmap v2 tuned lr of (point, opt, B) (2-seed mean, half-decade grid), shifted by
(N/64000)^-0.35 for the horizon (the cal_a1 m=32 tuned lr falls ~0.6-0.8x per doubling of N, horizon_m32_runs).

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_validation_cells.py <momentum.jsonl> <horizon.jsonl> m,a,beta ...
"""
import json
import math
import sys

import lora_teacher_ce_abmap_summary as base
import lora_teacher_ce_abmap_v2_summary as v2

MANT = {0: 1.0, 1: 1.8, 2: 3.0, 3: 5.5}


def snap(x):
    k = round(4 * math.log10(x))
    return float(f"{MANT[k % 4] * 10 ** (k // 4):.6g}")


def grid(center):
    k0 = round(4 * math.log10(center))
    return [snap(10 ** ((k0 + j) / 4)) for j in range(-3, 4)]


def main():
    out_m, out_h, pts = sys.argv[1], sys.argv[2], sys.argv[3:]
    R, _, _ = v2.load()
    with open(out_m, "w") as fm, open(out_h, "w") as fh:
        for p in pts:
            m, a, b = p.split(",")
            m, a, b = int(m), float(a), float(b)
            for op in ("dimuon", "polora", "nys"):
                for B in (16, 128):
                    lr0 = base.tune(R[(m, a, b, base.N0, op, B)])["lr"]
                    common = dict(opt=op, B=B, m=m, a=a, beta=b)
                    for b1 in (0.5, 0.9):
                        for lr in grid(lr0):
                            for s in range(4):
                                fm.write(json.dumps(dict(common, beta1=b1, lr=lr, seed=s, N=64000,
                                                         d1_fracs=[0.5])) + "\n")
                    for N in (128000, 256000, 512000):
                        for lr in grid(lr0 * (N / 64000) ** -0.35):
                            for s in range(3):
                                fh.write(json.dumps(dict(common, lr=lr, seed=s, N=N)) + "\n")


if __name__ == "__main__":
    main()
