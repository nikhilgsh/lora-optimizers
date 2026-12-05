"""Excess over the measured floor L∞ and token speedups for the CE LoRA toy horizon cells.

L∞ = held-out KL of the population-objective minimizer (scripts/toy/lora_teacher_ce_floor.py, floor_runs.jsonl):
mean over init seeds of the r=16 LoRA student (the toy's parameterization); the full-rank ΔW student is printed as a
reference. Per (B, N): tuned final L (seed mean at the best grid lr, lora_teacher_ce_horizon_summary.tune), excess
E = L - L∞, ratios E_nys/E_polora and E_nys/E_dimuon. Token speedup of nys over X at N = N'/N where N' solves
L_X(N') = L_nys(N), interpolating log E_X piecewise-linearly in log N over the measured N (no extrapolation: a
target outside X's measured range prints '>' / '<').

    python scripts/toy/lora_teacher_ce_floor_summary.py results/lora_teacher_ce/floor_runs.jsonl \
        results/lora_teacher_ce/horizon_N{64000,128000,256000,512000}.jsonl
"""
import json
import math
import sys

import numpy as np

from lora_teacher_ce_horizon_summary import load, tune


def speedup(Ns, EX, e_target):
    """N' with E_X(N') = e_target by log-log piecewise-linear interpolation; None + side if out of range."""
    lx, ly = np.log(Ns), np.log(EX)
    for i in range(len(Ns) - 1):
        lo, hi = sorted((ly[i], ly[i + 1]))
        if lo <= math.log(e_target) <= hi and ly[i] != ly[i + 1]:
            w = (math.log(e_target) - ly[i]) / (ly[i + 1] - ly[i])
            return math.exp(lx[i] + w * (lx[i + 1] - lx[i])), ""
    return None, ">" if e_target < min(EX) else "<"


def main():
    floor = [json.loads(l) for l in open(sys.argv[1])]
    print("# floor runs: population-objective Adam minimization; final_eval = held-out KL on the toy eval set")
    for d in floor:
        print(f"  {d['student']:4s} seed {d['init_seed']}  steps {d['steps']}  final_eval {d['final_eval']:.5f}  "
              f"final_pop {d['final_pop']:.5f} (n={d['n_pop']})  last-phase change {d['last_phase_change']:+.1e}")
    Linf = float(np.mean([d["final_eval"] for d in floor if d["student"] == "lora"]))
    Lfull = float(np.mean([d["final_eval"] for d in floor if d["student"] == "full"]))
    print(f"L_inf (lora r=16, seed mean) = {Linf:.5f};  full-rank student = {Lfull:.5f}")
    R = load([f"bw={p}" for p in sys.argv[2:]])
    Ns = sorted({N for _, N, _, _ in R})
    for B in (16, 128):
        best = {(o, N): tune(R[("bw", N, o, B)]) for o in ("dimuon", "polora", "nys") for N in Ns
                if ("bw", N, o, B) in R}
        print(f"\n# B={B}: tuned L (lr; * = unbracketed), excess E = L - L_inf, ratios of excess")
        for N in Ns:
            if not all((o, N) in best for o in ("dimuon", "polora", "nys")):
                continue
            E = {o: best[(o, N)]["loss"] - Linf for o in ("dimuon", "polora", "nys")}
            cells = "  ".join(f"{o} {best[(o, N)]['loss']:.4f}@{best[(o, N)]['lr']:g}"
                              f"{'' if best[(o, N)]['interior'] else '*'} E={E[o]:.4f}" for o in E)
            print(f"N={N:6d}  {cells}  E_nys/E_polora={E['nys'] / E['polora']:.3f}  "
                  f"E_nys/E_dimuon={E['nys'] / E['dimuon']:.3f}")
        print(f"# B={B}: token speedup of nys over X at N (N'/N, N' = tokens X needs to reach nys's tuned L at N)")
        for X in ("polora", "dimuon"):
            NX = [N for N in Ns if (X, N) in best]
            EX = [best[(X, N)]["loss"] - Linf for N in NX]
            parts = []
            for N in Ns:
                if ("nys", N) not in best:
                    continue
                Np, side = speedup(NX, EX, best[("nys", N)]["loss"] - Linf)
                parts.append(f"{N // 1000}k:{Np / N:.2f}" if Np else f"{N // 1000}k:{side}{NX[-1] / N:.2f}")
            print(f"  nys vs {X}: " + "  ".join(parts))


if __name__ == "__main__":
    main()
