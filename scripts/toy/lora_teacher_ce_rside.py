"""r x r (rank-side) whitening 2x2 at the sweep-G setting (m=128 a=1.5 beta=0.15 N=144000, all eager, beta1 0.9,
seeds 0-2, B 16 / 128, linear decay): whitening {on: polora (C_B = BᵀPB, C_A = AQAᵀ), off: polora_onesided
(C_A = C_B = I)} x magnitude rule {standard (rho = lr / (sigma_max(A) + sigma_max(B)), so ||U||_2 <= lr),
merged (--cw_merged_fro: ||U||_F = lr per pair)}, U = (alpha/r)(B dA + dB A).

Question: is the missing benefit of r x r whitening an lr pathology, i.e. does whitening change srank(U) and hence the
standard rule's schedule warp rho_t = ||U_t||_F / lr_t (<= sqrt(srank(U_t)) under the standard rule; = 1 under the
merged rule), hiding a benefit that appears under the merged rule?

Cells: polora_onesided (7-point quarter-decade grid around polora's G lr*), polora_onesided_mfro (9 points around
polora_mfro's G lr*), and probe reruns of polora / polora_mfro at their G lr* (polora B128 at lr* +-1 comes from the
dropped sweep-MS phase-2 partial, results/lora_teacher_ce/rside_2x2_runs_mspec_partial.jsonl: same cell spec, same
code commit 8aa71e4a). Every cell carries the h1 probe (eff = ||U||_F / lr_t, sr_U, sr_A, sr_B per pair per eval
step) and the gn probe (merged-weight gradient-norm window means). Tuned finals of polora / polora_mfro come from
results/lora_teacher_ce/radius_runs_G.jsonl (reused, not rerun); the reruns supply probe traces and a reproduction
check.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_rside.py cells <cells.jsonl> [extend]
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_rside.py summary "<gpu>" > results/lora_teacher_ce/rside_2x2_summary.txt
"""
import collections
import glob
import json
import math
import os
import sys

import numpy as np

import ce_momentum_summary as ms
import lora_teacher_ce_radius as rd

RES = rd.RES
G_RUNS = os.path.join(RES, "radius_runs_G.jsonl")
RUN_GLOB = os.path.join(RES, "rside_2x2_runs*.jsonl")
m_, a_, b_ = 128, 1.5, 0.15
N = 144000
SEEDS = (0, 1, 2)
BS = (16, 128)
NEW = dict(polora_onesided=("polora", 3), polora_onesided_mfro=("polora_mfro", 4))   # arm -> (G arm for centre, half)
G_ARMS = ("polora", "polora_mfro")
ARMS = ("polora", "polora_onesided", "polora_mfro", "polora_onesided_mfro")
BASE = dict(m=m_, a=a_, beta=b_, N=N, h1_diag=True, gn_diag=True, step_compile=False)

PREREG = """# Pre-registered reading (written before any rside run):
#   w_rule(B) = L*(polora_rule, B) - L*(polora_onesided_rule, B) (whitening effect; < 0 = whitening helps), paired per
#   seed, each arm at its own lr*. I(B) = w_mfro(B) - w_std(B) (paired per seed).
#   (W-lr) 'lr pathology' = w_std ~ 0 (|w_std| < 2 SE or > 0) AND w_mfro < 0 resolved (|w_mfro| > 2 SE) AND I < 0
#          resolved, at either B; mechanism check: whitening changes srank(U), i.e. the time-mean rho of polora and
#          polora_onesided differ under the standard rule.
#   (W-null) w_mfro ~ w_std (|I| < 2 SE) at both B -> the missing r-side benefit is not a magnitude-rule artefact."""


def _rows(paths):
    out = []
    for p in paths:
        for line in open(p):
            d = json.loads(line)
            if "knobs" in d:
                k = d["knobs"]
                if (d["m"], k["a"], k["beta"], k["N"]) == (m_, a_, b_, N):
                    d.setdefault("beta1", 0.9)
                    out.append(d)
    return out


def g_rows():
    return _rows([G_RUNS])


def new_rows():
    return _rows(sorted(glob.glob(RUN_GLOB)))


def tuned(rows):
    return ms.tune([r for r in rows if r["beta1"] == 0.9])


def cells(path, extend=False):
    """Initial grid (extend=False), or one-point edge extensions of the new arms from the rows on disk (extend=True)."""
    out = []
    if not extend:
        tg = tuned(g_rows())
        for op, (ref, half) in NEW.items():
            for B in BS:
                for l in rd.grid(tg[(ref, 0.9, B)]["lr"], half=half):
                    out += [dict(BASE, opt=op, B=B, lr=l, seed=s) for s in SEEDS]
        have = {(r["opt"], r["B"], r["lr"]) for r in new_rows()}
        for op in G_ARMS:
            for B in BS:
                l = tg[(op, 0.9, B)]["lr"]
                if (op, B, l) not in have:
                    out += [dict(BASE, opt=op, B=B, lr=l, seed=s) for s in SEEDS]
    else:
        tn = tuned(new_rows())
        for op in NEW:
            for B in BS:
                t = tn[(op, 0.9, B)]
                g_ = sorted(t["grid"])
                if t["bracketed"]:
                    continue
                k = round(4 * math.log10(t["lr"])) + (1 if t["lr"] == g_[-1] else -1)
                for j in (0, 1 if t["lr"] == g_[-1] else -1):
                    l = rd.snap(10 ** ((k + j) / 4))
                    out += [dict(BASE, opt=op, B=B, lr=l, seed=s) for s in SEEDS]
    with open(path, "w") as f:
        for c in out:
            f.write(json.dumps(c) + "\n")
    print(f"{len(out)} cells -> {path}")


def se(v):
    return float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")


def probe_traces(rows):
    """h1 / gn probes at each eval fraction, mean over seeds; per-pair quantities are the median (= mean of 2) over
    the toy's two LoRA pairs m1, m2."""
    h1 = collections.defaultdict(lambda: collections.defaultdict(list))
    gn = {}
    for r in rows:
        for p in r.get("probes", []):
            if p["kind"] == "h1":
                f = round(p["frac"], 4)
                for k_ in ("eff", "sr_U", "sr_A", "sr_B"):
                    h1[f][k_].append(float(np.median([p[s_][k_] for s_ in ("m1", "m2")])))
                # bound check of the standard rule: rho <= sqrt(sr_U) * ||U||_2 / lr; record ||U||_2 / lr per pair
                h1[f]["u2"].append(float(np.median([p[s_]["eff"] / math.sqrt(max(p[s_]["sr_U"], 1e-30))
                                                    for s_ in ("m1", "m2")])))
            elif p["kind"] == "gn":
                gn[r["seed"]] = p["windows"]
    h1m = {f: {k_: float(np.mean(x)) for k_, x in d.items()} for f, d in h1.items()}
    gnm = {}
    if gn:
        nw = min(len(w) for w in gn.values())
        for i in range(nw):
            ws = [gn[s][i] for s in gn]
            gnm[round(ws[0]["frac"], 4)] = float(np.mean([math.sqrt(w["gn_m1"] * w["gn_m2"]) for w in ws]))
    return h1m, gnm


def summary(gpu):
    G, R = g_rows(), new_rows()
    print(f"# r x r whitening 2x2 (rside) at m={m_} a={a_} beta={b_} N={N} (T = 9000 / 1125 at B16 / B128), linear "
          f"decay to 0, all eager (step_compiled False), beta1 0.9, seeds 0-2, GPU {gpu}.")
    print(f"# Runs: {RUN_GLOB} (new arms + probe reruns); reused tuned finals of polora / polora_mfro: {G_RUNS}.")
    print("# Code: scripts/toy/lora_teacher_ce_rside.py (cells / summary), scripts/toy/lora_teacher_ce_batched.py "
          "(variants polora_onesided = --precond one-sided, polora_onesided_mfro = --precond one-sided --cw_merged_fro; "
          "h1_record, gn_record).")
    print("# Regenerate: PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_rside.py summary \"<gpu>\"")
    print(PREREG)
    print("# Definitions. L*(arm, B) = 3-seed-mean final held-out KL at the arm's best grid lr (ce_momentum_summary.tune);"
          " +- = seed SE. d = paired-per-seed difference of finals, each arm at its own lr*, +- = SE of the 3 paired "
          "differences. ok = lr* strictly inside the arm's grid, EDGE = at a grid end.")
    src = [r for r in G if r["opt"] in G_ARMS] + [r for r in R if r["opt"] in NEW]
    tt = tuned(src)
    fin = {(r["opt"], r["B"], r["lr"], r["seed"]): (r["final"] if r["final"] is not None else math.inf) for r in src}

    def per_seed(op, B):
        t = tt[(op, 0.9, B)]
        return np.array([fin[(op, B, t["lr"], s)] for s in SEEDS])

    print("\n## Tuned finals: L*(B) +- seed SE @ lr* [grid lo..hi, bracket] (eta* = parabola vertex in ln lr)")
    for op in ARMS:
        parts = []
        for B in BS:
            t = tt.get((op, 0.9, B))
            if t is None:
                parts.append(f"B{B} n/a")
                continue
            v = per_seed(op, B)
            g_ = sorted(t["grid"])
            parts.append(f"B{B} {v.mean():.5f}+-{se(v):.5f} @{t['lr']:g} (eta* {t['eta_star']:.3g}) "
                         f"[{g_[0]:g}..{g_[-1]:g},{'ok' if t['bracketed'] else 'EDGE'}]")
        print(f"{op:21s} " + "   ".join(parts))
    print("\n## Grid means (3-seed mean final KL per lr)")
    for op in ARMS:
        for B in BS:
            t = tt.get((op, 0.9, B))
            if t:
                print(f"{op:21s} B{B:<4d} " + "  ".join(f"{l:g}:{m:.5f}" for l, (m, n) in sorted(t["grid"].items())))

    print("\n## Whitening effect w_rule = L*(polora_rule) - L*(polora_onesided_rule) and interaction "
          "I = w_mfro - w_std (all paired per seed; < 0 = whitening helps)")
    for B in BS:
        try:
            ws = per_seed("polora", B) - per_seed("polora_onesided", B)
            wm = per_seed("polora_mfro", B) - per_seed("polora_onesided_mfro", B)
            rs = per_seed("polora_mfro", B) - per_seed("polora", B)
            ro = per_seed("polora_onesided_mfro", B) - per_seed("polora_onesided", B)
        except KeyError:
            print(f"B{B}: n/a")
            continue
        I = wm - ws
        print(f"B{B}: w_std {ws.mean():+.5f}+-{se(ws):.5f}  w_mfro {wm.mean():+.5f}+-{se(wm):.5f}  "
              f"I {I.mean():+.5f}+-{se(I):.5f}  | rule effect (mfro - std): whitened {rs.mean():+.5f}+-{se(rs):.5f}  "
              f"one-sided {ro.mean():+.5f}+-{se(ro):.5f}")

    print("\n## Reproduction of reused sweep-G finals by the probe reruns: max |final_rerun - final_G| per (arm, B, lr)")
    gfin = {(r["opt"], r["B"], r["lr"], r["seed"]): r["final"] for r in G}
    for key in sorted({(r["opt"], r["B"], r["lr"]) for r in R if r["opt"] in G_ARMS}):
        ds_ = [abs(r["final"] - gfin[key + (r["seed"],)]) for r in R
               if (r["opt"], r["B"], r["lr"]) == key and r["final"] is not None and gfin.get(key + (r["seed"],))]
        if ds_:
            print(f"{key[0]:14s} B{key[1]:<4d} lr {key[2]:<6g} max|diff| {max(ds_):.2e} (n {len(ds_)})")

    print("\n## Probe traces at each arm's tuned lr (3-seed mean; per pair = median over the 2 LoRA pairs m1, m2). "
          "frac = step / T. rho = ||U||_F / lr_t, U = (alpha/r)(B dA + dB A) of that step (first order); "
          "sr_U = ||U||_F^2 / ||U||_2^2; sr_A, sr_B = ||dX||_F^2 / ||dX||_2^2; u2 = ||U||_2 / lr_t (standard rule: <= 1); "
          "gn = sqrt(gn_m1 gn_m2), gn_k = window-mean ||dL/dW_k||_F of the minibatch loss in the merged weights. "
          "first = 0.025, mid = 0.5, last = 1.0; tmean = mean over the 40 eval steps.")
    for op in ARMS:
        for B in BS:
            t = tt.get((op, 0.9, B))
            if t is None:
                continue
            rows = [r for r in R if r["opt"] == op and r["B"] == B and r["lr"] == t["lr"] and r.get("probes")]
            if not rows:
                print(f"{op:21s} B{B:<4d} lr* {t['lr']:g}: no probe rows")
                continue
            h1m, gnm = probe_traces(rows)
            fr = sorted(h1m)
            pick = [fr[0], min(fr, key=lambda f: abs(f - 0.5)), fr[-1]]
            tm = {k_: float(np.mean([h1m[f][k_] for f in fr])) for k_ in ("eff", "sr_U", "sr_A", "sr_B", "u2")}
            gf = sorted(gnm)
            gp = [gf[0], min(gf, key=lambda f: abs(f - 0.5)), gf[-1]] if gf else []
            print(f"{op:21s} B{B:<4d} lr* {t['lr']:g} (n seeds {len(rows)})")
            for k_ in ("eff", "sr_U", "sr_A", "sr_B", "u2"):
                name = "rho" if k_ == "eff" else k_
                print(f"   {name:5s} " + "  ".join(f"{f:.3f}: {h1m[f][k_]:.3f}" for f in pick) +
                      f"   tmean {tm[k_]:.3f}" + (f"   last/first {h1m[fr[-1]][k_] / h1m[fr[0]][k_]:.3f}"
                                                    if k_ == "eff" else ""))
            if gp:
                print("   gn    " + "  ".join(f"{f:.3f}: {gnm[f]:.4f}" for f in gp) +
                      f"   last/first {gnm[gp[-1]] / gnm[gp[0]]:.3f}")


def main():
    if sys.argv[1] == "cells":
        cells(sys.argv[2], extend=len(sys.argv) > 3 and sys.argv[3] == "extend")
    else:
        summary(sys.argv[2])


if __name__ == "__main__":
    main()
