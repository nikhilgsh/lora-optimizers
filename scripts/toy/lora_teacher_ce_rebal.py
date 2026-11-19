"""Forced gauge rebalancing on the standard PoLoRA magnitude rule at the sweep-G setting (m=128 a=1.5 beta=0.15
N=144000, T = 9000 / 1125 at B16 / B128, linear decay to 0, all eager, beta1 0.9, seeds 0-2).

Question: does factor balance alone give the merged Frobenius rule's (polora_mfro) B128 benefit? Under the standard rule
the factors drift out of balance (imb = (||A||_F^2 - ||B||_F^2) / (||A||_F^2 + ||B||_F^2) ~ -0.25 at B128); the merged
rule keeps imb near 0. polora_rebal{K} = polora + --cw_rebalance_every K: every K steps, after the update, each pair is
re-factored so B'A' = BA and B'^T B' = A'A'^T (utils.balance_lora_pair; momenta transported, P / Q untouched).

Cells: polora_rebal{1,10,100} on a 7-point quarter-decade grid around polora's G lr*, one-sided edge extensions until
lr* is interior. Every cell carries the h1 probe (ratio = ||U||_F / lr_t with U = (alpha/r)(B dA + dB A) measured
against the PRE-rebalance factors, sr_U, factor norms -> imb). Tuned finals of polora / polora_mfro come from
results/lora_teacher_ce/radius_runs_G.jsonl (reused, not rerun); their probe traces at G lr* come from the sweep-rside
probe reruns (results/lora_teacher_ce/rside_2x2_runs_1.jsonl, rside_2x2_runs_mspec_partial.jsonl).

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_rebal.py cells <cells.jsonl> [extend]
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_rebal.py summary "<gpu>" > results/lora_teacher_ce/rebal_summary.txt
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
RUN_GLOB = os.path.join(RES, "rebal_runs*.jsonl")
TRACE_RUNS = [os.path.join(RES, "rside_2x2_runs_1.jsonl"), os.path.join(RES, "rside_2x2_runs_mspec_partial.jsonl")]
m_, a_, b_ = 128, 1.5, 0.15
N = 144000
SEEDS = (0, 1, 2)
BS = (16, 128)
KS = (1, 10, 100)
NEW = {f"polora_rebal{k}": ("polora", 3) for k in KS}      # arm -> (G arm whose lr* centres the grid, half-width)
G_ARMS = ("polora", "polora_mfro")
ARMS = G_ARMS + tuple(NEW)
BASE = dict(m=m_, a=a_, beta=b_, N=N, h1_diag=True, step_compile=False)

PREREG = """# Pre-registered reading (written before any rebal run):
#   d_X(B) = L*(X, B) - L*(polora, B), e_X(B) = L*(X, B) - L*(polora_mfro, B), paired per seed, each arm at its own lr*.
#   (balance-is-mechanism) for some K: |e_rebalK(128)| < 2 SE AND d_rebalK(128) < 0 with |d| > 2 SE.
#   (time-profile-is-mechanism) every K: |d_rebalK(128)| < 2 SE (rebal ~ polora).
#   otherwise: partial (balance carries part of the mfro gain) or rebalancing hurts.
#   Confound to read alongside: rebalancing also changes the standard rule's realized step ratio_t = ||U||_F / lr_t
#   (the radius rho = lr / (sigma_max(A) + sigma_max(B)) depends on the gauge), so a rebal gain is a gain of
#   balance-plus-its-induced-time-profile, not of balance at the polora time profile.
#   Prediction (from the sweep-MS result that the merged rule's time profile alone carries ~0.9 of nys_mfro's B128 gain,
#   and a short-horizon smoke where rebal raised ratio_t above 1): d_rebal1(128) < 0 resolved with ~0.6 credence;
#   balance-is-mechanism with ~0.4 credence."""


def _rows(paths):
    out = []
    for p in paths:
        for line in open(p):
            d = json.loads(line)
            if "knobs" in d:
                k = d["knobs"]
                if (d["m"], k["a"], k["beta"], k["N"]) == (m_, a_, b_, N):
                    d.setdefault("beta1", 0.9)
                    if d["beta1"] == 0.9:
                        out.append(d)
    return out


def g_rows():
    return _rows([G_RUNS])


def new_rows():
    return _rows(sorted(glob.glob(RUN_GLOB)))


def cells(path, extend=False):
    """Initial grid (extend=False) or two-point one-sided edge extensions from the rows on disk (extend=True)."""
    out = []
    if not extend:
        tg = ms.tune(g_rows())
        for op, (ref, half) in NEW.items():
            for B in BS:
                for l in rd.grid(tg[(ref, 0.9, B)]["lr"], half=half):
                    out += [dict(BASE, opt=op, B=B, lr=l, seed=s) for s in SEEDS]
    else:
        tn = ms.tune(new_rows())
        for op in NEW:
            for B in BS:
                t = tn[(op, 0.9, B)]
                if t["bracketed"]:
                    continue
                g_ = sorted(t["grid"])
                up = t["lr"] == g_[-1]
                k = round(4 * math.log10(t["lr"])) + (1 if up else -1)
                for j in (0, 1 if up else -1):
                    l = rd.snap(10 ** ((k + j) / 4))
                    out += [dict(BASE, opt=op, B=B, lr=l, seed=s) for s in SEEDS]
    with open(path, "w") as f:
        for c in out:
            f.write(json.dumps(c) + "\n")
    print(f"{len(out)} cells -> {path}")


def se(v):
    return float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")


def probe_traces(rows):
    """h1 probe at each eval fraction, mean over seeds; per-pair quantities are the median (= mean of 2) over m1, m2."""
    h1 = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        for p in r.get("probes", []):
            if p["kind"] != "h1":
                continue
            f = round(p["frac"], 4)
            v = collections.defaultdict(list)
            for s_ in ("m1", "m2"):
                q = p[s_]
                fa, fb = q["fro_A"] ** 2, q["fro_B"] ** 2
                v["ratio"].append(q["eff"])
                v["sr_U"].append(q["sr_U"])
                v["imb"].append((fa - fb) / max(fa + fb, 1e-30))
                v["fro_A"].append(q["fro_A"])
                v["fro_B"].append(q["fro_B"])
            for k_, x in v.items():
                h1[f][k_].append(float(np.median(x)))
    return {f: {k_: float(np.mean(x)) for k_, x in d.items()} for f, d in h1.items()}


def summary(gpu):
    G, R = g_rows(), new_rows()
    src = [r for r in G if r["opt"] in G_ARMS] + [r for r in R if r["opt"] in NEW]
    tt = ms.tune(src)
    fin = {(r["opt"], r["B"], r["lr"], r["seed"]): (r["final"] if r["final"] is not None else math.inf) for r in src}

    def per_seed(op, B):
        t = tt[(op, 0.9, B)]
        return {s: fin[(op, B, t["lr"], s)] for s in SEEDS}

    def paired(o1, o2, B):
        a, b = per_seed(o1, B), per_seed(o2, B)
        d = [a[s] - b[s] for s in SEEDS]
        return float(np.mean(d)), se(d)

    print(f"# Sweep REBAL (forced gauge rebalancing on the standard PoLoRA rule) at m={m_} a={a_} beta={b_} N={N} "
          f"(T = 9000 / 1125 at B16 / B128), linear decay to 0, all eager, beta1 0.9, seeds 0-2, GPU {gpu}.")
    print(f"# Runs: new arms {RUN_GLOB}; reused tuned finals {G_RUNS}; polora / polora_mfro probe traces "
          f"{', '.join(TRACE_RUNS)}. Code: scripts/toy/lora_teacher_ce_rebal.py, scripts/toy/lora_teacher_ce_batched.py "
          "(polora_rebal{K} = _rebal(K), h1_record against W._pre_rebal), lora_playground/optim.py "
          "CurvatureWhitenLoRA._rebalance_pairs, lora_playground/utils.py balance_lora_pair.")
    print("# Regenerate: PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_rebal.py summary \"<gpu>\"")
    print(PREREG)
    print("# Definitions. L*(arm, B) = 3-seed-mean final held-out KL at the arm's best grid lr (ms.tune); +- = seed SE. "
          "d = paired-per-seed difference of finals vs polora, e = vs polora_mfro, each arm at its own lr*, +- = SE of "
          "the paired differences. ok = lr* strictly inside the arm's grid, EDGE otherwise.")
    print("\n## Tuned finals: L*(B) +- seed SE @ lr* [grid lo..hi, bracket] | d vs polora | e vs polora_mfro")
    for op in ARMS:
        parts = []
        for B in BS:
            t = tt.get((op, 0.9, B))
            if t is None:
                parts.append(f"B{B} n/a")
                continue
            v = list(per_seed(op, B).values())
            g_ = sorted(t["grid"])
            dm, ds = paired(op, "polora", B)
            em, es = paired(op, "polora_mfro", B)
            parts.append(f"B{B} {np.mean(v):.5f}+-{se(v):.5f} @{t['lr']:g} [{g_[0]:g}..{g_[-1]:g},"
                         f"{'ok' if t['bracketed'] else 'EDGE'}] d {dm:+.5f}+-{ds:.5f} e {em:+.5f}+-{es:.5f}")
        print(f"{op:16s} " + "   ".join(parts))
    print("\n## Ladders (3-seed mean final per lr)")
    for op in ARMS:
        for B in BS:
            t = tt.get((op, 0.9, B))
            if t is None:
                continue
            lrs = sorted({k[2] for k in fin if k[0] == op and k[1] == B})
            print(f"{op:16s} B{B:<4d} " + "  ".join(
                f"{l:g}:{np.mean([fin[(op, B, l, s)] for s in SEEDS if (op, B, l, s) in fin]):.5f}" for l in lrs))

    print("\n## Verdict per the pre-registered reading (B128)")
    bal, null = [], []
    for op in NEW:
        if (op, 0.9, 128) not in tt:
            continue
        dm, ds = paired(op, "polora", 128)
        em, es = paired(op, "polora_mfro", 128)
        brk = tt[(op, 0.9, 128)]["bracketed"]
        is_bal = abs(em) < 2 * es and dm < 0 and abs(dm) > 2 * ds
        is_null = abs(dm) < 2 * ds
        bal += [op] if is_bal else []
        null += [op] if is_null else []
        print(f"{op:16s} d {dm:+.5f}+-{ds:.5f} ({abs(dm) / max(ds, 1e-12):.1f} SE)  e {em:+.5f}+-{es:.5f} "
              f"({abs(em) / max(es, 1e-12):.1f} SE)  share of the mfro gain d / d_mfro = "
              f"{dm / paired('polora_mfro', 'polora', 128)[0]:+.2f}  bracketed {brk}  -> "
              f"{'balance-like' if is_bal else ('rebal ~ polora' if is_null else 'partial / other')}")
    dmf, smf = paired("polora_mfro", "polora", 128)
    print(f"polora_mfro      d {dmf:+.5f}+-{smf:.5f} (reference gain)")
    verdict = ("balance-is-mechanism (" + ", ".join(bal) + ")" if bal else
               "time-profile-is-mechanism (every K ~ polora)" if len(null) == len([o for o in NEW if (o, 0.9, 128) in tt])
               else "neither reading: partial or adverse (see rows above)")
    print(f"VERDICT: {verdict}")

    print("\n## Probe traces at each arm's tuned lr (3-seed mean; per pair = median over m1, m2). frac = step / T. "
          "ratio = ||U||_F / lr_t, U = (alpha/r)(B dA + dB A) of that step (first order; rebal arms: dA, dB against "
          "the pre-rebalance factors); imb = (|A|^2 - |B|^2) / (|A|^2 + |B|^2) of the factors entering the step; "
          "sr_U = ||U||_F^2 / ||U||_2^2. first = 0.025, mid = 0.5, last = 1.0; tmean = mean over the 40 eval steps.")
    tr = {}
    for r in _rows(TRACE_RUNS):
        if r["opt"] in G_ARMS:
            tr.setdefault((r["opt"], r["B"], r["lr"]), []).append(r)
    for r in R:
        tr.setdefault((r["opt"], r["B"], r["lr"]), []).append(r)
    for op in ARMS:
        for B in BS:
            t = tt.get((op, 0.9, B))
            if t is None:
                continue
            rows = [r for r in tr.get((op, B, t["lr"]), []) if r.get("probes")]
            if not rows:
                print(f"{op:16s} B{B:<4d} lr* {t['lr']:g}: no probe rows")
                continue
            h = probe_traces(rows)
            fr = sorted(h)
            pick = [fr[0], min(fr, key=lambda f: abs(f - 0.5)), fr[-1]]
            tm = {k_: float(np.mean([h[f][k_] for f in fr])) for k_ in ("ratio", "sr_U", "imb")}
            print(f"{op:16s} B{B:<4d} lr* {t['lr']:g} (n seeds {len(rows)})  " + "  ".join(
                f"[{f:.3f}] imb {h[f]['imb']:+.3f} ratio {h[f]['ratio']:.3f} sr_U {h[f]['sr_U']:.2f}" for f in pick)
                + f"  tmean imb {tm['imb']:+.3f} ratio {tm['ratio']:.3f} sr_U {tm['sr_U']:.2f}")


def main():
    if sys.argv[1] == "cells":
        cells(sys.argv[2], extend=len(sys.argv) > 3 and sys.argv[3] == "extend")
    else:
        summary(sys.argv[2])


if __name__ == "__main__":
    main()
