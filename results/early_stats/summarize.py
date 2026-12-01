"""Summarize results/early_stats/raw.json into change timescales (steps per e-fold) per module type and side.

For each interval (t0, t1), Δt = t1 - t0, per pair and side:
  τ_X   = Δt / |Δ ln X|                     X in trT, ell, K1, K16, sumK; and qshape (rms of centred Δ ln q_j)
  τ_rot = -Δt / ln(1 - rot_k)               mean cos² of the top-k principal angles decays e-fold in τ_rot steps
Tables print medians over the 16 layers (per module type x side) and over all 112 pairs.
Rotation vs lag (early steps): rot_k(t0, t0 + L) for L = 250..1750; linear in L = steady drift, flat = jitter floor.
usage: python results/early_stats/summarize.py  (reads raw_<arm>.json, writes results/early_stats/summary.json)
"""
import json
import os

import numpy as np

O = os.path.dirname(os.path.abspath(__file__))
R = {"pairs": {}, "states": {}}
for _a in ("lin_cand_lr0.12", "lin_cand_l1_lr0.12"):
    _r = json.load(open(os.path.join(O, f"raw_{_a}.json")))
    R["pairs"].update(_r["pairs"]); R["states"].update(_r["states"]); R["names"] = _r["names"]
names = R["names"]
MODS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ARMS = ["lin_cand_lr0.12", "lin_cand_l1_lr0.12"]
STEPS = list(range(250, 2001, 250)) + [4500, 6000, 7500, 8500]
CONS = list(zip(STEPS[:-1], STEPS[1:]))
QS = ["trT", "ell", "K1", "K16", "sumK"]


def tau_of(rec, dt):
    out = {}
    for x in QS:
        v = abs(rec[f"dln_{x}"])
        out[x] = dt / max(v, 1e-12)
    out["qshape"] = dt / max(rec["qshape"], 1e-12)
    for k in (16, 256):
        out[f"rot{k}"] = -dt / np.log(max(1 - rec[f"rot_{k}"], 1e-12))
        out[f"rotraw{k}"] = -dt / np.log(max(1 - rec[f"rot_raw_{k}"], 1e-12))
    return out


def per_group(arm, t0, t1):
    recs = R["pairs"][f"{arm}|{t0}|{t1}"]
    dt = t1 - t0
    g = {}
    for i, n in enumerate(names):
        m = n.split(".")[1]
        for s in ("A", "B"):
            g.setdefault((m, s), []).append(tau_of(recs[i][s], dt))
            g.setdefault(("all", s), []).append(tau_of(recs[i][s], dt))
    return {k: {q: float(np.median([r[q] for r in v])) for q in v[0]} for k, v in g.items()}


def signed(arm, t0, t1, key):
    return float(np.median([r[s][key] for r in R["pairs"][f"{arm}|{t0}|{t1}"] for s in ("A", "B")]))


summary = {"cons": {}, "lag": {}, "trend": {}}
COLS = ["trT", "ell", "K1", "K16", "qshape", "rot16", "rot256", "rotraw256"]
for arm in ARMS:
    print(f"\n=== {arm}: τ (steps per e-fold), median over all 112 pairs, side A | side B")
    print(f"{'interval':>11s} " + " ".join(f"{c:>15s}" for c in COLS) + "   signed med Δln(trT, ell, K1)")
    for t0, t1 in CONS:
        if f"{arm}|{t0}|{t1}" not in R["pairs"]:
            continue
        g = per_group(arm, t0, t1)
        summary["cons"][f"{arm}|{t0}|{t1}"] = {f"{k[0]}|{k[1]}": v for k, v in g.items()}
        row = " ".join(f"{g[('all', 'A')][c]:7.0f}|{g[('all', 'B')][c]:<7.0f}" for c in COLS)
        tr = [signed(arm, t0, t1, f"dln_{x}") for x in ("trT", "ell", "K1")]
        summary["trend"][f"{arm}|{t0}|{t1}"] = tr
        print(f"{t0:5d}-{t1:<5d} {row}   {tr[0]:+.3f} {tr[1]:+.3f} {tr[2]:+.3f}")

# per module type, window medians of the interval medians
WIN = {"250-1000": [(250, 500), (500, 750), (750, 1000)],
       "1000-2000": [(1000, 1250), (1250, 1500), (1500, 1750), (1750, 2000)],
       "2000-8500": [(2000, 4500), (4500, 6000), (6000, 7500), (7500, 8500)]}
summary["window"] = {}
for arm in ARMS:
    print(f"\n=== {arm}: τ per module type and side, median over the window's intervals (layers: median)")
    for w, ivs in WIN.items():
        print(f"-- window {w}")
        print(f"{'module':>10s} " + " ".join(f"{c:>15s}" for c in COLS))
        for m in MODS + ["all"]:
            vals = {}
            for c in COLS:
                vals[c] = [float(np.median([summary["cons"][f"{arm}|{a}|{b}"][f"{m}|{s}"][c] for a, b in ivs
                                            if f"{arm}|{a}|{b}" in summary["cons"]] or [np.nan]))
                           for s in ("A", "B")]
            summary["window"][f"{arm}|{w}|{m}"] = vals
            print(f"{m:>10s} " + " ".join(f"{vals[c][0]:7.0f}|{vals[c][1]:<7.0f}" for c in COLS))

# rotation vs lag, early window, all pairs both sides
for arm in ARMS:
    print(f"\n=== {arm}: 1 - mean cos² vs lag L (mapped coordinates), median over pairs/sides, from t0 = 250 and 1000")
    for t0 in (250, 1000):
        line = []
        for t1 in range(t0 + 250, 2001, 250):
            if f"{arm}|{t0}|{t1}" not in R["pairs"]:
                continue
            recs = R["pairs"][f"{arm}|{t0}|{t1}"]
            r16 = float(np.median([r[s]["rot_16"] for r in recs for s in ("A", "B")]))
            r256 = float(np.median([r[s]["rot_256"] for r in recs for s in ("A", "B")]))
            dK = float(np.median([abs(r[s]["dln_K1"]) for r in recs for s in ("A", "B")]))
            dT = float(np.median([abs(r[s]["dln_trT"]) for r in recs for s in ("A", "B")]))
            summary["lag"][f"{arm}|{t0}|{t1}"] = {"rot16": r16, "rot256": r256, "absdlnK1": dK, "absdlntrT": dT}
            line.append(f"L={t1 - t0:4d}: rot16 {r16:.3f} rot256 {r256:.3f} |ΔlnK1| {dK:.3f} |ΔlnT| {dT:.3f}")
        print(f"t0={t0}\n  " + "\n  ".join(line))

# fast tail: 10th percentile over all 224 pair-sides of τ, per interval
for arm in ARMS:
    print(f"\n=== {arm}: 10th-percentile τ over all pair-sides (the fastest-changing 10%)")
    print(f"{'interval':>11s} " + " ".join(f"{c:>9s}" for c in COLS))
    for t0, t1 in CONS:
        if f"{arm}|{t0}|{t1}" not in R["pairs"]:
            continue
        recs = R["pairs"][f"{arm}|{t0}|{t1}"]
        T = [tau_of(r[s], t1 - t0) for r in recs for s in ("A", "B")]
        p10 = {c: float(np.percentile([x[c] for x in T], 10)) for c in COLS}
        summary.setdefault("p10", {})[f"{arm}|{t0}|{t1}"] = p10
        print(f"{t0:5d}-{t1:<5d} " + " ".join(f"{p10[c]:9.0f}" for c in COLS))

# absolute state medians per step (all pairs, A | B)
for arm in ARMS:
    print(f"\n=== {arm}: state medians over 112 pairs, A | B: trT, ell, K1, K16, sumK/d")
    for st in STEPS:
        if f"{arm}|{st}" not in R["states"]:
            continue
        S = R["states"][f"{arm}|{st}"]
        f = lambda s, x: float(np.median([p[s][x] for p in S]))
        g = lambda s: float(np.median([p[s]["sumK"] / p[s]["d"] for p in S]))
        print(f"{st:5d} trT {f('A','trT'):.3e}|{f('B','trT'):.3e} ell {f('A','ell'):.4f}|{f('B','ell'):.4f} "
              f"K1 {f('A','K1'):8.2f}|{f('B','K1'):8.2f} K16 {f('A','K16'):7.2f}|{f('B','K16'):7.2f} sumK/d {g('A'):.3f}|{g('B'):.3f}")

# random-subspace reference 1 - k/d
print("\nrandom reference 1 - k/d: k=16: d=512 0.969, 2048 0.992, 8192 0.998; k=256: d=512 0.5, 2048 0.875, 8192 0.969")
json.dump(summary, open(os.path.join(O, "summary.json"), "w"), indent=1)
