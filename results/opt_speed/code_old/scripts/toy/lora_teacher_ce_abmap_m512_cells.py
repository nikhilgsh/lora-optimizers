"""Sweep M cells: m in {256, 512} x a in {1, 1.5, 2} x beta in {0.05, 0.15} x B {16, 128} x dimuon / polora / nys x seeds
0, 1 at N = 144000 (T = 9000 / 1125 = the LLM's step counts). lr: 5 half-decade points around the m = 128 tuned lr of the
same (a, beta, B, opt) at N = 64000 (abmap_v2), shifted by (144000/64000)^-0.35 and snapped to the half-decade grid.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_abmap_m512_cells.py <out.jsonl> [ms as betas]
Sweep M2: ... <out.jsonl> 64,128 1,1.5,2 0.15
"""
import json
import math
import sys

import lora_teacher_ce_abmap_summary as base
import lora_teacher_ce_abmap_v2_summary as v2

N = 144000


def half_decade(x):
    k = round(2 * math.log10(x))
    return float(f"{(1 if k % 2 == 0 else 3) * 10 ** (k // 2):.6g}")


def main():
    R, _, _ = v2.load()
    ms = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else (256, 512)
    as_ = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else (1.0, 1.5, 2.0)
    bs = [float(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else (0.05, 0.15)
    with open(sys.argv[1], "w") as f:
        for m in ms:
            for a in as_:
                for b in bs:
                    for B in (16, 128):
                        for op in ("dimuon", "polora", "nys"):
                            c = base.tune(R[(128, a, b, base.N0, op, B)])["lr"] * (N / base.N0) ** -0.35
                            k0 = round(2 * math.log10(c))
                            for k in range(k0 - 2, k0 + 3):
                                lr = half_decade(10 ** (k / 2))
                                for s in (0, 1):
                                    f.write(json.dumps(dict(opt=op, B=B, m=m, a=a, beta=b, lr=lr, seed=s, N=N)) + "\n")


if __name__ == "__main__":
    main()
