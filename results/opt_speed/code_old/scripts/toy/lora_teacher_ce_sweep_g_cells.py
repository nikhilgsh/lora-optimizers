"""Sweep G cells: magnitude-rule arms at the M2 best setting m=128 a=1.5 beta=0.15, N=144000, B {16,32,64,128},
seeds 0-2, beta1 0.9; plus beta1 0.5 at B128 for nys / nys_fro / nys_mfro. Standard and noradius arms: lr centres from
the M2 tuned lr (abmap_m2_runs, via lora_teacher_ce_radius.cells with ABMAP_TAG=abmap_m2 ABMAP_N0=144000); fro / mfro:
the F centres (M2's polora lr* here, 0.3 / 1 at B16 / B128, matches cal_a1's scale, ratio 1). Run with --no-step_compile.

    ABMAP_TAG=abmap_m2 ABMAP_N0=144000 PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_sweep_g_cells.py <out>
"""
import json
import sys

import lora_teacher_ce_radius as rd

G = (128, 1.5, 0.15)
N = 144000


def main():
    out = rd.cells(N, [G])                                         # polora, polora_noradius, nys, nys_noradius, dimuon
    m, a, b = G
    for B in rd.BS:
        c = rd.interp(rd.F_CENTRE[16], rd.F_CENTRE[128], B)
        for op in rd.FRO_ARMS:
            for l in rd.grid(c, half=3 if op.endswith("_fro") else 4):
                for s in rd.SEEDS:
                    out.append(dict(opt=op, B=B, m=m, a=a, beta=b, lr=l, seed=s, N=N))
    centre128 = {"nys": None, "nys_fro": rd.F_CENTRE[128], "nys_mfro": rd.F_CENTRE[128]}
    std = sorted({c["lr"] for c in out if c["opt"] == "nys" and c["B"] == 128})
    centre128["nys"] = std[len(std) // 2]
    for op, c in centre128.items():                                 # beta1 0.5 optima sit ~2x higher (momentum_v2)
        for l in rd.grid(c * 1.8):
            for s in rd.SEEDS:
                out.append(dict(opt=op, B=128, m=m, a=a, beta=b, lr=l, seed=s, N=N, beta1=0.5))
    with open(sys.argv[1], "w") as f:
        for c in out:
            f.write(json.dumps(c) + "\n")
    print(len(out))


if __name__ == "__main__":
    main()
