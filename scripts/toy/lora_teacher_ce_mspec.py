"""Sweep MS at the sweep-G setting (m=128 a=1.5 beta=0.15 N=144000, all eager, beta1 0.9, seeds 0-2, B 16 / 128):
decompose why the merged Frobenius rule (nys_mfro) differs from the standard Nystrom rule (nys).

The merged rule changes (i) the time profile (||scale (B dA + dB A)||_F = lr_t exactly per pair) and (ii) the A/B
split (unit-Frobenius factor directions instead of c_X W_X / sigma_max(W_X)). nys_mspec (--cw_merged_keep_split)
changes (i) only: the standard rule's dA, dB times one per-pair scalar.

Phase 1: nys_mspec on a 9-point quarter-decade grid around nys_mfro's G lr*, plus probe reruns of nys, nys_mfro,
dimuon, dimuon_mfro at their G lr* and +-1 grid neighbour. Phase 2: r x r whitening under each rule: polora_onesided
(7-point grid around polora's lr*), polora_onesided_mfro (9-point grid around polora_mfro's lr*), probe reruns of
polora, polora_mfro. Every new cell carries the h1 probe (realized step at each eval step: eff = ||U||_F / lr_t,
factor norms, sigma_max, sr_U) and the gn probe (per-step merged-weight gradient norm and minibatch loss -> window
means and spike flags); lora_teacher_ce_batched.h1_record / gn_record.

Tuned finals of the arms that exist in sweep G come from results/lora_teacher_ce/radius_runs_G.jsonl (reused, not
rerun); the reruns supply only probe traces and a reproduction check of the G finals.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_mspec.py cells 1 <cells.jsonl>
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_mspec.py summary "<gpu>" > results/lora_teacher_ce/mspec_summary.txt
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
MS_GLOB = os.path.join(RES, "mspec_runs_*.jsonl")
m_, a_, b_ = 128, 1.5, 0.15
N = 144000
SEEDS = (0, 1, 2)
BS = (16, 128)
NEW_GRID = {1: dict(nys_mspec=("nys_mfro", 4)),
            2: dict(polora_onesided=("polora", 3), polora_onesided_mfro=("polora_mfro", 4))}
RERUN = {1: ("nys", "nys_mfro", "dimuon", "dimuon_mfro"), 2: ("polora", "polora_mfro")}
NYS_ARMS = ("nys", "nys_mspec", "nys_mfro", "dimuon", "dimuon_mfro")
WH_ARMS = ("polora", "polora_onesided", "polora_mfro", "polora_onesided_mfro")
LLM = ("LLM reference (coordinator's numbers, not re-read here): realized merged step / lr drifts to 0.6x (B16) and "
       "0.8x (B128) for Nystrom standard, 1.5-2x for DiMuon; final adapter param_l2 Nystrom B16 271, B128 standard 238, "
       "B128 merged 284, DiMuon B16 198, B128 218.")

PREREG = """# Pre-registered reading (written before any MS run):
#   (MS1) decomposition at B in {16, 128}: with d_X = L*(X) - L*(nys) paired per seed,
#         nys_mspec ~ nys_mfro (|d_mspec - d_mfro| < 2 SE and d_mfro resolved) -> the time profile (i) carries the
#         merged rule's effect; nys_mspec ~ nys -> the A/B split (ii) carries it; in between -> both.
#   (MS2) whitening 2x2: w_rule(B) = L*(polora_rule) - L*(polora_onesided_rule); the hypothesis 'r x r whitening helps
#         only under the merged rule' predicts w_mfro < 0 resolved and w_standard ~ 0 at both B."""


def g_rows():
    out = []
    for line in open(G_RUNS):
        d = json.loads(line)
        k = d["knobs"]
        if (d["m"], k["a"], k["beta"], k["N"]) == (m_, a_, b_, N):
            d.setdefault("beta1", 0.9)
            out.append(d)
    return out


def ms_rows():
    out = []
    for p in sorted(glob.glob(MS_GLOB)):
        for line in open(p):
            d = json.loads(line)
            if "knobs" in d:
                d.setdefault("beta1", 0.9)
                out.append(d)
    return out


def tuned(rows):
    return ms.tune([r for r in rows if r["beta1"] == 0.9])


def cells(phase, path):
    tg = tuned(g_rows())
    base = dict(m=m_, a=a_, beta=b_, N=N, h1_diag=True, gn_diag=True, step_compile=False)
    out = []
    for op, (ref, half) in NEW_GRID[phase].items():
        for B in BS:
            for l in rd.grid(tg[(ref, 0.9, B)]["lr"], half=half):
                out += [dict(base, opt=op, B=B, lr=l, seed=s) for s in SEEDS]
    for op in RERUN[phase]:
        for B in BS:
            for l in rd.grid(tg[(op, 0.9, B)]["lr"], half=1):
                out += [dict(base, opt=op, B=B, lr=l, seed=s) for s in SEEDS]
    with open(path, "w") as f:
        for c in out:
            f.write(json.dumps(c) + "\n")
    print(f"phase {phase}: {len(out)} cells")


def se(v):
    return float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")


def probe_traces(rows):
    """h1 / gn probes at fixed fractions, mean over seeds; per-pair values are the median (= mean of 2) over m1, m2."""
    h1 = collections.defaultdict(lambda: collections.defaultdict(list))
    gn = collections.defaultdict(list)
    spikes = []
    for r in rows:
        for p in r.get("probes", []):
            if p["kind"] == "h1":
                v = {}
                for s_ in ("m1", "m2"):
                    q = p[s_]
                    fa, fb = q["fro_A"] ** 2, q["fro_B"] ** 2
                    v.setdefault("ratio", []).append(q["eff"])
                    v.setdefault("fro_A", []).append(q["fro_A"])
                    v.setdefault("fro_B", []).append(q["fro_B"])
                    v.setdefault("sig_A", []).append(q["sig_A"])
                    v.setdefault("sig_B", []).append(q["sig_B"])
                    v.setdefault("imb", []).append((fa - fb) / max(fa + fb, 1e-30))
                    v.setdefault("sr_U", []).append(q["sr_U"])
                    v.setdefault("l2sq", []).append(fa + fb)
                f = round(p["frac"], 4)
                for k_, x in v.items():
                    h1[f][k_].append(float(np.sum(x)) if k_ == "l2sq" else float(np.median(x)))
            elif p["kind"] == "gn":
                gn[r["seed"]] = p["windows"]
                spikes.append((r["seed"], p["gn_spikes"], p["loss_spikes"], p["gn_max_ratio"], p["gn_spike_steps"][:3],
                               p["loss_spike_steps"][:3]))
    h1m = {f: {k_: float(np.mean(x)) for k_, x in d.items()} for f, d in h1.items()}
    for f in h1m:
        h1m[f]["param_l2"] = math.sqrt(h1m[f].pop("l2sq"))
    gnm = {}
    if gn:
        nw = min(len(w) for w in gn.values())
        for i in range(nw):
            ws = [gn[s][i] for s in gn]
            gnm[round(ws[0]["frac"], 4)] = {k_: float(np.mean([w[k_] for w in ws])) for k_ in ("gn_m1", "gn_m2", "loss")}
    return h1m, gnm, spikes


def summary(gpu):
    G, M = g_rows(), ms_rows()
    new_arms = {op for ph in NEW_GRID.values() for op in ph}
    print(f"# Sweep MS (merged-rule decomposition + r x r whitening 2x2) at m={m_} a={a_} beta={b_} N={N} "
          f"(T = 9000 / 1125 at B16 / B128), linear decay to 0, all eager, beta1 0.9, seeds 0-2, GPU {gpu}.")
    print(f"# Runs: new arms + probe reruns {MS_GLOB}; reused tuned finals {G_RUNS}. Code: "
          "scripts/toy/lora_teacher_ce_mspec.py, scripts/toy/lora_teacher_ce_batched.py (nys_mspec, polora_onesided_mfro,"
          " h1_record, gn_record), lora_playground/optim.py merged_fro_step(factor_norm='keep') / --cw_merged_keep_split.")
    print("# Regenerate: PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_mspec.py summary \"<gpu>\"")
    print(PREREG)
    print("# Definitions. L*(arm, B) = 3-seed-mean final held-out KL at the arm's best grid lr (ms.tune); +- = seed SE. "
          "d = paired-per-seed difference of finals, each arm at its own lr*, +- = SE of the paired differences. "
          "bracketed = lr* strictly inside the arm's grid. Arms in sweep G are tuned from radius_runs_G.jsonl only.")
    src = [r for r in G if r["opt"] not in new_arms] + [r for r in M if r["opt"] in new_arms]
    tt = tuned(src)
    fin = {}
    for r in src:
        fin[(r["opt"], r["B"], r["lr"], r["seed"])] = r["final"] if r["final"] is not None else math.inf

    def per_seed(op, B):
        t = tt[(op, 0.9, B)]
        return {s: fin[(op, B, t["lr"], s)] for s in SEEDS}

    def paired(o1, o2, B):
        a, b = per_seed(o1, B), per_seed(o2, B)
        d = [a[s] - b[s] for s in SEEDS]
        return float(np.mean(d)), se(d)

    for title, arms, ref in (("Nystrom decomposition", NYS_ARMS, "nys"), ("r x r whitening 2x2", WH_ARMS, "polora")):
        print(f"\n## {title}: L*(B) +- seed SE @ lr* [grid lo..hi, bracketed?] | d vs {ref} (paired)")
        for op in arms:
            parts = []
            for B in BS:
                t = tt.get((op, 0.9, B))
                if t is None:
                    parts.append(f"B{B} n/a")
                    continue
                v = list(per_seed(op, B).values())
                g_ = sorted(t["grid"])
                dm, ds = paired(op, ref, B)
                parts.append(f"B{B} {np.mean(v):.5f}+-{se(v):.5f} @{t['lr']:g} [{g_[0]:g}..{g_[-1]:g},"
                             f"{'ok' if t['bracketed'] else 'EDGE'}] d {dm:+.5f}+-{ds:.5f}")
            print(f"{op:21s} " + "   ".join(parts))
    print("\n## MS1 decomposition: d_mspec, d_mfro vs nys and d_mspec - d_mfro (paired per seed)")
    for B in BS:
        dms, sms = paired("nys_mspec", "nys", B)
        dmf, smf = paired("nys_mfro", "nys", B)
        dd, sd_ = paired("nys_mspec", "nys_mfro", B)
        frac = dms / dmf if abs(dmf) > 0 else float("nan")
        print(f"B{B}: d_mspec {dms:+.5f}+-{sms:.5f}  d_mfro {dmf:+.5f}+-{smf:.5f}  mspec-mfro {dd:+.5f}+-{sd_:.5f}  "
              f"share of the mfro effect carried by the time profile d_mspec/d_mfro = {frac:+.2f}")
    print("\n## MS2 whitening effect w_rule = L*(polora_rule) - L*(polora_onesided_rule), paired per seed")
    for B in BS:
        try:
            ws, ss = paired("polora", "polora_onesided", B)
            wm, sm = paired("polora_mfro", "polora_onesided_mfro", B)
            print(f"B{B}: w_standard {ws:+.5f}+-{ss:.5f}  w_mfro {wm:+.5f}+-{sm:.5f}")
        except KeyError:
            print(f"B{B}: n/a (phase 2 not run)")

    print("\n## Reproduction of reused sweep-G finals by the probe reruns (same cell, different batch layout): "
          "max |final_rerun - final_G| over seeds, per (arm, B, lr)")
    gfin = {(r["opt"], r["B"], r["lr"], r["seed"]): r["final"] for r in G}
    worst = 0.0
    for key in sorted({(r["opt"], r["B"], r["lr"]) for r in M if r["opt"] not in new_arms}):
        ds_ = [abs(r["final"] - gfin[key + (r["seed"],)]) for r in M
               if (r["opt"], r["B"], r["lr"]) == key and r["final"] is not None and gfin.get(key + (r["seed"],))]
        if ds_:
            worst = max(worst, max(ds_))
            print(f"{key[0]:14s} B{key[1]:<4d} lr {key[2]:<6g} max|diff| {max(ds_):.2e} (n {len(ds_)})")
    print(f"# worst {worst:.2e}")

    print("\n## Probe traces at each arm's tuned lr (3-seed mean; per pair = median over m1, m2). frac = step / T "
          "(first eval 0.025). ratio = ||scale (B dA + dB A)||_F / lr_t of that step; |A|,|B| = Frobenius norms; "
          "sA, sB = sigma_max; imb = (|A|^2 - |B|^2) / (|A|^2 + |B|^2); sr_U = ||U||_F^2 / sigma_max(U)^2 of the merged "
          "step U; l2 = sqrt(sum over m1, m2 of |A|^2 + |B|^2) (the toy's param_l2).")
    print("# " + LLM)
    allrows = G + M
    for arms in (NYS_ARMS, WH_ARMS):
        for op in arms:
            for B in BS:
                t = tt.get((op, 0.9, B))
                if t is None:
                    continue
                rows = [r for r in M if r["opt"] == op and r["B"] == B and r["lr"] == t["lr"] and r.get("probes")]
                if not rows:
                    print(f"{op:21s} B{B:<4d} lr* {t['lr']:g}: no probe rows")
                    continue
                h1m, gnm, spikes = probe_traces(rows)
                fr = sorted(h1m)
                pick = [fr[0], min(fr, key=lambda f: abs(f - 0.5)), fr[-1]]
                print(f"{op:21s} B{B:<4d} lr* {t['lr']:g}")
                for f in pick:
                    v = h1m[f]
                    print(f"   frac {f:5.3f}: ratio {v['ratio']:.3f}  |A| {v['fro_A']:.3f} |B| {v['fro_B']:.3f}  "
                          f"sA {v['sig_A']:.3f} sB {v['sig_B']:.3f}  imb {v['imb']:+.3f}  sr_U {v['sr_U']:.2f}  "
                          f"l2 {v['param_l2']:.3f}")
                tm = {k_: float(np.mean([h1m[f][k_] for f in fr])) for k_ in ("ratio", "sr_U")}
                print(f"   ratio last/first {h1m[fr[-1]]['ratio'] / h1m[fr[0]]['ratio']:.3f}  time-mean ratio "
                      f"{tm['ratio']:.3f}  time-mean sr_U {tm['sr_U']:.2f}")
                gf = sorted(gnm)
                if gf:
                    gp = [gf[0], min(gf, key=lambda f: abs(f - 0.5)), gf[-1]]
                    print("   grad norm (window mean, m1 / m2) " + "  ".join(
                        f"frac {f:.3f}: {gnm[f]['gn_m1']:.4f}/{gnm[f]['gn_m2']:.4f}" for f in gp))
                ns = sum(s[1] for s in spikes)
                nl = sum(s[2] for s in spikes)
                mr = max(max(s[3]) for s in spikes) if spikes else float("nan")
                print(f"   spikes over {len(spikes)} seeds: grad-norm ratio>3: {ns}, loss>5 running sd: {nl}, "
                      f"max step-to-step gn ratio {mr:.2f}"
                      + (f"; first loss spikes (step, z) {[s[5] for s in spikes if s[5]]}" if nl else ""))
    # spikes over ALL probe cells (incl. off-optimum lrs)
    print("\n## Spike counts over every probed cell (arm, B, lr): grad-norm ratio > 3 | loss > 5 running sd | max gn ratio")
    for key in sorted({(r["opt"], r["B"], r["lr"]) for r in M}):
        rows = [r for r in M if (r["opt"], r["B"], r["lr"]) == key]
        _, _, sp = probe_traces(rows)
        if sp:
            print(f"{key[0]:21s} B{key[1]:<4d} lr {key[2]:<6g} {sum(s[1] for s in sp):4d} | {sum(s[2] for s in sp):4d} | "
                  f"{max(max(s[3]) for s in sp):.2f}" + ("" if all(r["final"] is not None for r in rows) else "  (diverged seeds)"))


def main():
    if sys.argv[1] == "cells":
        cells(int(sys.argv[2]), sys.argv[3])
    else:
        summary(sys.argv[2])


if __name__ == "__main__":
    main()
