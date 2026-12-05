"""Sweeps H1 (magnitude-rule mechanism probe) and H2 (factorwise rank-side preconditioning) at the sweep-G setting
m=128 a=1.5 beta=0.15 N=144000, all arms eager, beta1 0.9, seeds 0-2.

H1: polora, nys, polora_noradius, polora_mfro at B16 and B128 at each arm's sweep-G tuned lr, with the runner's h1
probe (lora_teacher_ce_batched.h1_record) at every eval step (T/40): realized dA, dB of that step.
H2: polora_fw (--precond factorwise) and polora_fw_mfro (+ --cw_merged_fro) x B {16, 128} x a quarter-decade grid;
references (polora, polora_mfro, nys_mfro, dimuon, dimuon_mfro) from radius_runs_G.jsonl.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius_H.py cells <out.jsonl>
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius_H.py summary "<gpu>" > results/lora_teacher_ce/radius_H_summary.txt
"""
import collections
import json
import math
import os
import sys

import numpy as np

import ce_momentum_summary as ms
import lora_teacher_ce_radius as rd

RES = rd.RES
G_RUNS = os.path.join(RES, "radius_runs_G.jsonl")
H_RUNS = os.path.join(RES, "radius_H_runs.jsonl")
m_, a_, b_ = 128, 1.5, 0.15
N = 144000
SEEDS = (0, 1, 2)
H1_ARMS = ("polora", "nys", "polora_noradius", "polora_mfro")
H2_ARMS = ("polora_fw", "polora_fw_mfro")
REFS = ("polora", "polora_mfro", "nys_mfro", "dimuon", "dimuon_mfro")

PREREG = """# Pre-registered readings (written and committed before any H run):
#   H1 (why the spectral / radius rule hurts at large batch). Spectral rule: dX = -c_X rho W_X / sigma_max(W_X), rho =
#   lr / (c_A sigma_max(B) + c_B sigma_max(A)); the effective step eff = ||B dA + dB A||_F / lr_t factors as
#   eff = (rho / lr) * K, K = ||B W_A/sigma_max(W_A) + W_B/sigma_max(W_B) A||_F. Between B16 and B128 at the tuned lrs,
#   ln(eff128 / eff16) = ln(rho/lr ratio) + ln(K ratio). Candidates:
#     (i)  factor-norm growth shrinking rho: the rho/lr ratio term carries most (> 1/2) of ln(eff128 / eff16);
#     (ii) direction stable rank sr = (||W||_F / sigma_max(W))^2 changing with batch noise: the K term carries most of it
#          and sr differs between B16 and B128 in the same direction;
#     (iii) neither (both terms small, or they cancel).
#   H2. One-sided preconditioning (dropping the r x r whitening) changed little earlier, so predicted:
#     L*(polora_fw_mfro, B128) - L*(dimuon, B128) within +-0.0003 (a tie); < -0.0005 would mean rank-side preconditioning
#     is the missing large-batch lever."""


def tuned(rows):
    for r in rows:
        r.setdefault("beta1", 0.9)
    return ms.tune([r for r in rows if r["beta1"] == 0.9])


def g_rows():
    rows = []
    for line in open(G_RUNS):
        d = json.loads(line)
        k = d["knobs"]
        if (d["m"], k["a"], k["beta"], k["N"]) == (m_, a_, b_, N):
            rows.append(d)
    return rows


def cells(out_path):
    tg = tuned(g_rows())
    out = []
    for op in H1_ARMS:
        for B in (16, 128):
            lr = tg[(op, 0.9, B)]["lr"]
            for s in SEEDS:
                out.append(dict(opt=op, B=B, m=m_, a=a_, beta=b_, lr=lr, seed=s, N=N, h1_diag=True))
    for op, ref in (("polora_fw", "polora"), ("polora_fw_mfro", "polora_mfro")):
        for B in (16, 128):
            c = tg[(ref, 0.9, B)]["lr"]
            for l in rd.grid(c, half=3 if op == "polora_fw" else 4):
                for s in SEEDS:
                    out.append(dict(opt=op, B=B, m=m_, a=a_, beta=b_, lr=l, seed=s, N=N))
    with open(out_path, "w") as f:
        for c in out:
            f.write(json.dumps(c) + "\n")
    print(len(out))


def summary(gpu):
    print(f"# CE toy sweeps H1 / H2 at m={m_} a={a_} beta={b_} N={N} (T = 9000 / 1125 at B16 / B128), all eager, beta1 0.9, "
          f"seeds 0-2, GPU {gpu}.\n# Runs: {H_RUNS} (H1 probe cells and H2 grid); references {G_RUNS}. Code: "
          "scripts/toy/lora_teacher_ce_batched.py (h1_record), this script.\n# Regenerate: PYTHONPATH=scripts/toy python "
          "scripts/toy/lora_teacher_ce_radius_H.py summary \"<gpu>\"")
    print(PREREG)
    H = [json.loads(l) for l in open(H_RUNS)]
    # ---------------- H1
    print("\n## H1 probe (mean over seeds and the two LoRA modules; frac = step / T at the eval steps). rho/lr = "
          "sigma_max(dA) / lr_t; sr_X = (||dX||_F / sigma_max(dX))^2 (direction stable rank, r = 16); K = eff / (rho/lr); "
          "eff = ||B dA + dB A||_F / lr_t. For noradius rho = lr (rho/lr = 1); for mfro eff = 1 by construction.")
    agg = {}
    for op in H1_ARMS:
        for B in (16, 128):
            rows = [r for r in H if r["opt"] == op and r["B"] == B and r.get("probes")]
            pts = collections.defaultdict(list)
            for r in rows:
                for p in r["probes"]:
                    if p["kind"] != "h1":
                        continue
                    for s_ in ("m1", "m2"):
                        q = p[s_]
                        rl = q["rho_A"] / p["lr_t"]
                        pts[round(p["frac"], 3)].append(dict(rl=rl, sigA=q["sig_A"], sigB=q["sig_B"], srA=q["sr_A"],
                                                             srB=q["sr_B"], eff=q["eff"], K=q["eff"] / rl))
            fr = sorted(pts)
            agg[(op, B)] = {f: {k: float(np.mean([d[k] for d in pts[f]])) for k in pts[f][0]} for f in fr}
            lr = rows[0]["lr"] if rows else float("nan")
            print(f"{op:16s} B={B:3d} lr={lr:g}")
            for f in (0.25, 0.5, 0.75, 1.0):
                if f in agg[(op, B)]:
                    v = agg[(op, B)][f]
                    print(f"   frac {f:4.2f}: rho/lr {v['rl']:.4f}  sigma_max(A) {v['sigA']:.3f}  sigma_max(B) {v['sigB']:.3f}  "
                          f"sr_A {v['srA']:.2f}  sr_B {v['srB']:.2f}  K {v['K']:.4f}  eff {v['eff']:.4f}")
            tm = {k: float(np.mean([agg[(op, B)][f][k] for f in fr])) for k in ("rl", "srA", "srB", "K", "eff")}
            agg[(op, B, "mean")] = tm
            print(f"   time-mean : rho/lr {tm['rl']:.4f}  sr_A {tm['srA']:.2f}  sr_B {tm['srB']:.2f}  K {tm['K']:.4f}  "
                  f"eff {tm['eff']:.4f}")
    print("\n## H1 decomposition, B128 vs B16 at the tuned lrs (time means): ln(eff ratio) = ln(rho/lr ratio) + ln(K ratio);"
          " realized merged step ratio = eff ratio x lr ratio")
    for op in H1_ARMS:
        a16, a128 = agg.get((op, 16, "mean")), agg.get((op, 128, "mean"))
        if not (a16 and a128):
            continue
        lr16 = next(r["lr"] for r in H if r["opt"] == op and r["B"] == 16)
        lr128 = next(r["lr"] for r in H if r["opt"] == op and r["B"] == 128)
        le, lrl, lk = (math.log(a128[k] / a16[k]) for k in ("eff", "rl", "K"))
        share = lrl / le if abs(le) > 1e-9 else float("nan")
        print(f"{op:16s} eff128/eff16 {a128['eff'] / a16['eff']:.3f} (ln {le:+.3f} = rho/lr {lrl:+.3f} + K {lk:+.3f}; rho share "
              f"{share:+.2f})  sr_A {a16['srA']:.2f}->{a128['srA']:.2f}  sr_B {a16['srB']:.2f}->{a128['srB']:.2f}  "
              f"lr ratio {lr128 / lr16:.2f}  realized step ratio {a128['eff'] * lr128 / (a16['eff'] * lr16):.2f}")
    # ---------------- H2
    print("\n## H2: L*(B) (3-seed mean at the tuned lr, * = lr* at a grid edge), pen = (L*128 - L*16)/L*16, and paired gaps")
    rows = g_rows() + [r for r in H if r["opt"] in H2_ARMS]
    tt = tuned(rows)
    for op in H2_ARMS + REFS:
        t16, t128 = tt.get((op, 0.9, 16)), tt.get((op, 0.9, 128))
        if not (t16 and t128):
            continue
        print(f"{op:16s} B16 {t16['best']:.4f}@{t16['lr']:g}{'' if t16['bracketed'] else '*'}  B128 {t128['best']:.4f}@"
              f"{t128['lr']:g}{'' if t128['bracketed'] else '*'}  pen {100 * (t128['best'] - t16['best']) / t16['best']:+.2f}%")

    def paired(o1, o2, B):
        t1, t2 = tt.get((o1, 0.9, B)), tt.get((o2, 0.9, B))
        d = [t1["per_seed"][s] - t2["per_seed"][s] for s in SEEDS]
        return f"{np.mean(d):+.4f}±{ms.sd(d) / math.sqrt(len(d)):.4f}"
    print("# gaps X - dimuon | X - polora_mfro | X - polora, B16 ; B128")
    for op in H2_ARMS:
        print(f"{op:16s} B16 {paired(op, 'dimuon', 16)} | {paired(op, 'polora_mfro', 16)} | {paired(op, 'polora', 16)} ;"
              f" B128 {paired(op, 'dimuon', 128)} | {paired(op, 'polora_mfro', 128)} | {paired(op, 'polora', 128)}")
    t1, t2 = tt[("polora_fw_mfro", 0.9, 128)], tt[("dimuon", 0.9, 128)]
    d = float(np.mean([t1["per_seed"][s] - t2["per_seed"][s] for s in SEEDS]))
    verdict = "TIE (as predicted)" if abs(d) <= 0.0003 else ("LEVER (< -0.0005)" if d < -0.0005 else "neither tie nor lever")
    print(f"# H2 pre-registered: L*(polora_fw_mfro,128) - L*(dimuon,128) = {d:+.4f} -> {verdict}")


if __name__ == "__main__":
    if sys.argv[1] == "cells":
        cells(sys.argv[2])
    else:
        summary(sys.argv[2])
