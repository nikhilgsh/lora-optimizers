"""Warp scan: which CE-toy knob sets the size of the standard-rule schedule warp (nys, dimuon), for calibrating the toy
to the LLM's warp drift.

Warp rho_t = ||U_t||_F / lr_t, U = scale (B dA + dB A) (h1_record's `eff`). drift = rho(last eval) / rho(first eval,
frac 0.025), per pair, median over the toy's two LoRA pairs (m1, m2), 3-seed mean (the mspec_summary definition:
ratio of the seed means of the per-pair medians; the per-seed ratio's SE is printed alongside).

Probe-only reruns (h1_diag) of nys and dimuon (standard rules) at B 16 / 128, 3 seeds, at each arm's tuned lr from
EXISTING sweeps (no lr re-tuning; LR_STAR below names the source of every value), plus the +-1 quarter-decade
neighbours so the drift's sensitivity to lr is visible. Settings: the six radius-sweep settings and one-knob moves from
sweep G (m=128 a=1.5 beta=0.15 N=144000): a in {1, 2}, beta in {0.5, 1.0}, m in {32, 512}, LoRA rank r in {8, 64}.
The init scale of A is not exposed by the runner (lora_teacher.LoRALin: PEFT kaiming bound 1/sqrt(d_in)), so it is
not scanned.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_warp_scan.py cells <cells.jsonl> [--center_only]
    python scripts/toy/lora_teacher_ce_batched_list.py --cells <cells.jsonl> --out results/lora_teacher_ce/warp_scan_runs.jsonl \
        --base_scale 1 --delta_scale 0.3 --procs <P>
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_warp_scan.py summary "<gpu>" > results/lora_teacher_ce/warp_scan_summary.txt
"""
import collections
import json
import math
import os
import sys

import numpy as np

import lora_teacher_ce_radius as rd

RES = rd.RES
RUNS = os.path.join(RES, "warp_scan_runs.jsonl")
N = 144000
SEEDS = (0, 1, 2)
BS = (16, 128)
ARMS = ("nys", "dimuon")

# name -> (knobs, {(arm, B): lr*}, source of lr*). lr* = ce_momentum_summary.tune over beta1 0.9 linear-decay rows.
_RAD = "radius sweep, 3 seeds, quarter-decade grid"
_M2 = "abmap_m2 (2 seeds, half-decade grid)"
SETTINGS = {
    "cal_a1 m32 a1 b.15": (dict(m=32, a=1.0, beta=0.15), {("nys", 16): 0.3, ("nys", 128): 0.55,
                           ("dimuon", 16): 0.018, ("dimuon", 128): 0.055}, "radius_runs_144k_cal.jsonl; " + _RAD),
    "m128 a2 b.5": (dict(m=128, a=2.0, beta=0.5), {("nys", 16): 0.18, ("nys", 128): 0.3,
                    ("dimuon", 16): 0.01, ("dimuon", 128): 0.03}, "radius_runs_144k_val_a2.jsonl; " + _RAD),
    "m128 a1.5 b.5 (G, beta .5)": (dict(m=128, a=1.5, beta=0.5), {("nys", 16): 0.18, ("nys", 128): 0.3,
                                   ("dimuon", 16): 0.01, ("dimuon", 128): 0.03},
                                   "radius_runs_144k_val_a15.jsonl; " + _RAD),
    "m32 a1.5 b.15 (G, m 32)": (dict(m=32, a=1.5, beta=0.15), {("nys", 16): 0.3, ("nys", 128): 0.55,
                                ("dimuon", 16): 0.018, ("dimuon", 128): 0.055},
                                "radius_runs_144k_val{,_m32}.jsonl; " + _RAD),
    "m256 a2 b.15": (dict(m=256, a=2.0, beta=0.15), {("nys", 16): 0.3, ("nys", 128): 1.8,
                     ("dimuon", 16): 0.018, ("dimuon", 128): 0.055},
                     "radius_runs_F_std256.jsonl + abmap_m512_*; " + _RAD),
    "G m128 a1.5 b.15": (dict(m=128, a=1.5, beta=0.15), {("nys", 16): 0.3, ("nys", 128): 0.55,
                         ("dimuon", 16): 0.018, ("dimuon", 128): 0.055}, "radius_runs_G.jsonl; " + _RAD),
    "G, a 1": (dict(m=128, a=1.0, beta=0.15), {("nys", 16): 0.3, ("nys", 128): 1.0,
               ("dimuon", 16): 0.03, ("dimuon", 128): 0.1}, "abmap_m2_runs.jsonl; " + _M2),
    "G, a 2": (dict(m=128, a=2.0, beta=0.15), {("nys", 16): 0.3, ("nys", 128): 1.0,
               ("dimuon", 16): 0.03, ("dimuon", 128): 0.1}, "abmap_m2_runs.jsonl; " + _M2),
    "G, beta 1": (dict(m=128, a=1.5, beta=1.0), {("nys", 16): 0.1, ("nys", 128): 0.3,
                  ("dimuon", 16): 0.01, ("dimuon", 128): 0.03},
                  "BORROWED: same (m, a, beta) at N=64000, abmap_v2_runs_m128.jsonl (2 seeds, half-decade); "
                  "no N=144000 tune exists"),
    "G, m 512": (dict(m=512, a=1.5, beta=0.15), {("nys", 16): 0.3, ("nys", 128): 1.0,
                 ("dimuon", 16): 0.03, ("dimuon", 128): 0.1}, "abmap_m512_runs*.jsonl (2 seeds, half-decade)"),
    "G, r 8": (dict(m=128, a=1.5, beta=0.15, r=8), {("nys", 16): 0.3, ("nys", 128): 0.55,
               ("dimuon", 16): 0.018, ("dimuon", 128): 0.055}, "BORROWED: G's r16 lr* (no rank-8 tune)"),
    "G, r 64": (dict(m=128, a=1.5, beta=0.15, r=64), {("nys", 16): 0.3, ("nys", 128): 0.55,
                ("dimuon", 16): 0.018, ("dimuon", 128): 0.055}, "BORROWED: G's r16 lr* (no rank-64 tune)"),
}
LLM = {("nys", 16): 0.60, ("nys", 128): 0.81, ("dimuon", 16): 1.95, ("dimuon", 128): 1.54}
LLM_IMB = {("nys", 16): -0.41, ("nys", 128): -0.22}


def cells(path, center_only=False):
    out = []
    for name, (kn, lrs, _) in SETTINGS.items():
        for (op, B), lr in lrs.items():
            ladder = [lr] if center_only else rd.grid(lr, half=1)
            for l in ladder:
                out += [dict(dict(r=16, N=N), **kn, opt=op, B=B, lr=l, seed=s, h1_diag=True, step_compile=False)
                        for s in SEEDS]
    with open(path, "w") as f:
        for c in out:
            f.write(json.dumps(c) + "\n")
    print(f"{len(out)} cells")


def se(v):
    return float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")


def key_of(r):
    k = r["knobs"]
    return (r["m"], k["a"], k["beta"], k["r"], k["N"])


def setting_key(kn):
    return (kn["m"], kn["a"], kn["beta"], kn.get("r", 16), N)


def per_seed(row):
    """Per-pair medians (= mean of m1, m2) at the first and last h1 probe of one run."""
    h1 = sorted((p for p in row.get("probes", []) if p["kind"] == "h1"), key=lambda p: p["frac"])
    if not h1:
        return None

    def med(p, f):
        return float(np.median([f(p[s]) for s in ("m1", "m2")]))

    def imb(q):
        a, b = q["fro_A"] ** 2, q["fro_B"] ** 2
        return (a - b) / (a + b)

    def u(q):                       # ||U||_2 / lr = eff / sqrt(sr_U)
        return q["eff"] / math.sqrt(q["sr_U"])

    f0, f1 = h1[0], h1[-1]
    return dict(frac0=f0["frac"], frac1=f1["frac"], rho0=med(f0, lambda q: q["eff"]), rho1=med(f1, lambda q: q["eff"]),
                u0=med(f0, u), u1=med(f1, u), sr0=med(f0, lambda q: q["sr_U"]), sr1=med(f1, lambda q: q["sr_U"]),
                imb0=med(f0, imb), imb1=med(f1, imb),
                nA0=med(f0, lambda q: q["fro_A"]), nA1=med(f1, lambda q: q["fro_A"]),
                nB0=med(f0, lambda q: q["fro_B"]), nB1=med(f1, lambda q: q["fro_B"]),
                final=row["final"])


def load():
    rows = collections.defaultdict(list)
    for line in open(RUNS):
        r = json.loads(line)
        rows[(key_of(r), r["opt"], r["B"], r["lr"])].append(r)
    return rows


def agg(rs):
    ps = [per_seed(r) for r in rs]
    ps = [p for p in ps if p is not None and p["final"] is not None]
    if not ps:
        return None
    m = {k: float(np.mean([p[k] for p in ps])) for k in ps[0]}
    m["n"] = len(ps)
    m["drift"] = m["rho1"] / m["rho0"]                         # ratio of seed means (mspec_summary definition)
    m["drift_se"] = se([p["rho1"] / p["rho0"] for p in ps])
    m["u_drift"] = m["u1"] / m["u0"]
    m["sr_drift"] = m["sr1"] / m["sr0"]
    m["finals"] = {r["seed"]: r["final"] for r in rs if r["final"] is not None}
    return m


def summary(gpu):
    rows = load()
    print(f"# Warp scan: standard-rule schedule warp of nys and dimuon across CE-toy settings, linear decay, beta1 0.9, "
          f"N={N} (T = 9000 / 1125 at B16 / B128), seeds 0-2, eager, base_scale 1 delta_scale 0.3, GPU {gpu}.")
    print(f"# Runs: {RUNS}. Code: scripts/toy/lora_teacher_ce_warp_scan.py (cells / summary), "
          "scripts/toy/lora_teacher_ce_batched_list.py, lora_teacher_ce_batched.h1_record.")
    print("# Regenerate: PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_warp_scan.py summary \"<gpu>\"")
    print("# Definitions (all per LoRA pair, then median over the toy's 2 pairs m1, m2, then mean over 3 seeds):")
    print("#   rho_t = ||U_t||_F / lr_t, U = scale (B dA + dB A) of the step at eval t (h1 `eff`).")
    print("#   drift = rho(last eval, frac 1.0) / rho(first eval, frac 0.025), as ratio of seed means; +- = SE of the "
          "per-seed ratio.")
    print("#   u = ||U||_2 / lr_t = rho / sqrt(sr_U); u_dr, sr_dr = last/first ratios of u and of sr_U = ||U||_F^2/||U||_2^2 "
          "(drift = u_dr * sqrt(sr_dr) up to seed averaging).")
    print("#   imb = (||A||_F^2 - ||B||_F^2) / (||A||_F^2 + ||B||_F^2) at the last eval; |A|,|B| growth = last/first "
          "Frobenius norm.")
    print("#   lr = the arm's tuned lr from an existing sweep (source per setting); lr-1 / lr+1 = quarter-decade "
          "neighbours, rerun only to show the drift's lr sensitivity. KL = final held-out KL (3-seed mean).")
    print("# LLM targets (Llama-3.2-1B r256, linear decay, tuned lr; docs/notes/lora_effective_schedule.md §4): drift "
          "Nystrom 0.60 / 0.81, PoLoRA 0.64 / 0.82, DiMuon 1.95 / 1.54 (B16 / B128); end imb Nystrom -0.41 / -0.22; "
          "Nystrom - DiMuon at B16 = -0.0020 (-0.58% rel).")

    print("\n## Drift at the tuned lr: setting | arm B | lr | drift +- SE | u_dr sr_dr | imb end | |A|,|B| growth | KL")
    table = {}
    for name, (kn, lrs, src) in SETTINGS.items():
        sk = setting_key(kn)
        print(f"\n### {name}  (lr* source: {src})")
        for op in ARMS:
            for B in BS:
                lr = lrs[(op, B)]
                m = agg(rows.get((sk, op, B, lr), []))
                if m is None:
                    print(f"  {op:6s} B{B:<4d} lr {lr:<6g} no rows")
                    continue
                table[(name, op, B)] = m
                print(f"  {op:6s} B{B:<4d} lr {lr:<6g} drift {m['drift']:.3f}+-{m['drift_se']:.3f}  "
                      f"u_dr {m['u_drift']:.3f} sr_dr {m['sr_drift']:.3f}  rho0 {m['rho0']:.3f}  "
                      f"imb end {m['imb1']:+.3f} (start {m['imb0']:+.3f})  "
                      f"|A| x{m['nA1'] / m['nA0']:.2f} |B| x{m['nB1'] / m['nB0']:.2f}  KL {m['final']:.5f} (n {m['n']})")

    print("\n## Compact table (tuned lr): drift nys B16 / B128 | dimuon B16 / B128 | imb end nys B16 / B128 | "
          "nys - dimuon KL at B16 (paired per seed, +- SE; rel %)")
    print(f"{'LLM target':28s} nys 0.60 / 0.81 | dimuon 1.95 / 1.54 | imb -0.41 / -0.22 | -0.0020 (-0.58%)")
    for name, (kn, lrs, _) in SETTINGS.items():
        g = lambda op, B, f: table[(name, op, B)][f] if (name, op, B) in table else float("nan")
        gap = "n/a"
        if (name, "nys", 16) in table and (name, "dimuon", 16) in table:
            a, b = table[(name, "nys", 16)]["finals"], table[(name, "dimuon", 16)]["finals"]
            d = [a[s] - b[s] for s in SEEDS if s in a and s in b]
            if d:
                gap = (f"{np.mean(d):+.5f}+-{se(d):.5f} ({100 * np.mean(d) / table[(name, 'dimuon', 16)]['final']:+.2f}%)")
        print(f"{name:28s} nys {g('nys', 16, 'drift'):.2f} / {g('nys', 128, 'drift'):.2f} | dimuon "
              f"{g('dimuon', 16, 'drift'):.2f} / {g('dimuon', 128, 'drift'):.2f} | imb {g('nys', 16, 'imb1'):+.2f} / "
              f"{g('nys', 128, 'imb1'):+.2f} | {gap}")

    print("\n## lr sensitivity: drift at lr-1 / lr* / lr+1 (quarter-decade) and KL at each (lr* is not re-tuned here; "
          "a lower KL at a neighbour is printed, not acted on)")
    for name, (kn, lrs, _) in SETTINGS.items():
        sk = setting_key(kn)
        for op in ARMS:
            for B in BS:
                parts = []
                for l in rd.grid(lrs[(op, B)], half=1):
                    m = agg(rows.get((sk, op, B, l), []))
                    parts.append(f"{l:g}: " + ("n/a" if m is None else f"{m['drift']:.2f} KL {m['final']:.5f}"))
                print(f"{name:28s} {op:6s} B{B:<4d} " + " | ".join(parts))


def main():
    if sys.argv[1] == "cells":
        cells(sys.argv[2], center_only="--center_only" in sys.argv)
    else:
        summary(sys.argv[2])


if __name__ == "__main__":
    main()
