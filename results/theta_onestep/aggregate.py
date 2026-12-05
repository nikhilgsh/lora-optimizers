"""Per-side table, per-d medians and the (a)-(d) verdicts for the one-step θ* and the rules R3, R5
(sides/*.json from onestep.py). usage: python aggregate.py

Columns (all θ in units of τ̄ = tr T̄/d):
  γ        d/n_eff
  emp      θ* maximizing (2) with measured noise T̂ = T̄ ± aD (mean curve of the two draws)
  emp_cal  emp × cal, cal = θ*_W(S)/θ*_W(eig Wishart(S, 96 r_eff)) with S = eig(T̄) (truth_noise_check.py): undoes the
           downward bias of using the noisy T̄ as the truth (calibrated on T̄'s own spectrum, so approximate)
  wde      θ* of the Wishart deterministic equivalent (5) on eig(T̄) (= WPTZ Thm 3 population optimum)
  R5       WPTZ Thm 4 data-driven θ* from eig(T̂) only (geometric mean over the two draws)
  R3       Granziol-Baskerville (15), target τ̄I: N_ema/tr T ≡ γ(1 + 1/PR)
  1/PR     tr T̄²/(tr T̄)²
  emp8     emp at n = 8 n_eff;  x1/x8 = emp/emp8
  D*/d     one-step objective (2) at emp;  D(X)/D* the objective at rule X relative to the optimum (emp curve)
"""
import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
BASIN = (0.028, 0.1125)
CAL = {}
if os.path.exists(os.path.join(HERE, "truth_noise.jsonl")):
    for l in open(os.path.join(HERE, "truth_noise.jsonl")):
        c = json.loads(l); CAL[c["side"]] = c["cal"]
R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "sides", "*.json")))]
print(f"sides: {len(R)}")
rows = []
for r in sorted(R, key=lambda r: (r["d"], r["side"])):
    a1, a8 = r["arms"]["1"], r["arms"]["8"]
    e, e8 = a1["emp"], a8["emp"]
    g = a1["gamma"]
    grid = np.array(r["grid"])
    cur = np.mean([a1["emp+"]["curve"], a1["emp-"]["curve"]], 0)
    Dat = lambda x: float(np.interp(np.log(x), np.log(grid), cur)) / e["Dmax"]
    rows.append(dict(side=r["side"].replace("model.layers.", "L"), d=r["d"], g=g, emp=e["theta"],
                     emp_x=e["theta"] * a1["wde"]["theta"] / a1["wde_T1"]["theta"],
                     emp_cal=e["theta"] * CAL.get(r["side"], np.nan), wde=a1["wde"]["theta"],
                     R5=e["r5"], R3=r["r3"], inv_pr=r["inv_pr"], emp8=e8["theta"], R5_8=e8["r5"], wde8=a8["wde"]["theta"],
                     Dstar=e["Dmax"], D_g=Dat(g), D_R3=Dat(r["r3"]), D_R5=Dat(e["r5"]), D_lo=Dat(BASIN[0]),
                     D_hi=Dat(BASIN[1])))
cols = ["d", "g", "emp", "emp_cal", "wde", "R5", "R3", "inv_pr", "emp8", "Dstar", "D_g", "D_R3", "D_R5", "D_lo", "D_hi"]
hdr = ["d", "γ", "emp", "emp_cal", "wde", "R5", "R3", "1/PR", "emp8", "D*/d", "D(γ)/D*", "D(R3)/D*", "D(R5)/D*",
       "D(.028)/D*", "D(.1125)/D*"]
print(("{:28s}" + "{:>10s}" * len(hdr)).format("side", *hdr))
for w in rows:
    print(("{:28s}{:>10d}" + "{:>10.3g}" * (len(cols) - 1)).format(w["side"], *[w[c] for c in cols]))
    w["emp_over_g"] = w["emp"] / w["g"]

print("\nper-d medians [min, max]")
for d in sorted({w["d"] for w in rows}):
    sub = [w for w in rows if w["d"] == d]
    print(f"d={d} (n={len(sub)})")
    for k in cols[1:] + ["emp_over_g"]:
        v = np.array([w[k] for w in sub])
        print(f"   {k:10s} {np.median(v):.4g} [{v.min():.3g}, {v.max():.3g}]")

print("\nverdicts")
ds = np.array([w["d"] for w in rows])
for rule, k, k8 in (("one-step θ* (measured noise)", "emp", "emp8"), ("θ* truth-noise calibrated", "emp_cal", None),
                    ("R5 WPTZ Thm 4 data-driven", "R5", "R5_8"), ("Wishart DE / WPTZ Thm 3", "wde", "wde8"),
                    ("R3 Granziol, N_ema/tr T", "R3", None)):
    v = np.array([w[k] for w in rows]); g = np.array([w["g"] for w in rows])
    m2048 = np.median(v[ds == 2048])
    meds = {d: np.median(v[ds == d]) for d in sorted(set(ds))}
    print(f"{rule}")
    print(f"   (a) median at d=2048 = {m2048:.4g}; in basin {BASIN}: {BASIN[0] <= m2048 <= BASIN[1]}")
    print(f"   (b) medians by d: " + ", ".join(f"{d}: {m:.4g}" for d, m in meds.items())
          + f"; Spearman(θ, d) = {spearmanr(v, ds)[0]:.2f}")
    if k8:
        v8 = np.array([w[k8] for w in rows])
        ex = np.log(v / v8) / np.log(8)
        print(f"   (c) θ(8 n_eff) < θ(n_eff): {int((v8 < v).sum())}/{len(v)}; d ln θ/d ln γ median {np.median(ex):.3g} "
              f"[{ex.min():.3g}, {ex.max():.3g}]")
    ratio = v / g
    print(f"   (d) θ/(γτ̄) in [0.5, 2]: {int(((ratio >= 0.5) & (ratio <= 2)).sum())}/{len(v)}; median {np.median(ratio):.3g} "
          f"[{ratio.min():.3g}, {ratio.max():.3g}]")
emp = np.array([w["emp"] for w in rows])
print(f"\nR5/emp median {np.median([w['R5']/w['emp'] for w in rows]):.3g}; wde/emp median "
      f"{np.median([w['wde']/w['emp'] for w in rows]):.3g}; Spearman(emp, R5) {spearmanr(emp, [w['R5'] for w in rows])[0]:.2f}")

# ---- linear-shrinkage block (shrink.py -> shrink.jsonl) ----
SP = os.path.join(HERE, "shrink.jsonl")
if os.path.exists(SP):
    S = {}
    for l in open(SP):
        x = json.loads(l); S[x["side"]] = x
    S = sorted(S.values(), key=lambda x: (x["d"], x["side"]))
    print(f"\nlinear shrinkage βT̂+(1-β)τ̂I, θ/τ̄=(1-β)/β  (sides: {len(S)}; '*' = Stein optimum at the grid edge 1e-6)")
    keys = ["L1", "L2_flat", "L2_k16", "L2_k64", "L2_k256", "L3", "L3s"]
    print(("{:28s}{:>6s}{:>8s}{:>7s}" + "{:>10s}" * len(keys) + "{:>7s}" * 4).format(
        "side", "d", "γ", "k_flat", *keys, "top1", "top10", "top64", "top256"))
    for x in S:
        o = x["by_s"]["1"]
        vals = [f"{o[k]:.3g}" + ("*" if o.get(k + "_edge") else "") for k in keys]
        print(("{:28s}{:>6d}{:>8.3g}{:>7d}" + "{:>10s}" * len(keys) + "{:>7.3f}" * 4).format(
            x["side"].replace("model.layers.", "L"), x["d"], o["gamma"], x["k_flat"], *vals,
            *[x["frac"][k] for k in ("1", "10", "64", "256")]))
    ds = np.array([x["d"] for x in S]); g = np.array([x["by_s"]["1"]["gamma"] for x in S])
    print("per-d medians: top-k trace fractions")
    for d in sorted(set(ds)):
        print(f"   d={d}: " + ", ".join(f"top{k} {np.median([x['frac'][k] for x in S if x['d'] == d]):.3f}"
                                         for k in ("1", "10", "64", "256"))
              + f", k_flat {np.median([x['k_flat'] for x in S if x['d'] == d]):.0f}")
    for k in keys:
        v = np.array([x["by_s"]["1"][k] for x in S]); v8 = np.array([x["by_s"]["8"][k] for x in S])
        edge = np.array([bool(x["by_s"]["1"].get(k + "_edge")) for x in S])
        meds = {d: np.median(v[ds == d]) for d in sorted(set(ds))}
        m2048 = meds.get(2048, np.nan)
        r = v / g
        ok = ~edge & ~np.array([bool(x["by_s"]["8"].get(k + "_edge")) for x in S])
        ex = np.log(v[ok] / v8[ok]) / np.log(8)
        print(f"{k}: (a) d=2048 median {m2048:.4g} in basin: {BASIN[0] <= m2048 <= BASIN[1]} | (b) medians "
              + ", ".join(f"{d}: {m:.3g}" for d, m in meds.items())
              + f", Spearman(θ,d) {spearmanr(v, ds)[0]:.2f} | (c) θ(8n)<θ(n): {int((v8 < v).sum())}/{len(v)}, "
              f"d lnθ/d lnγ median {np.median(ex):.3g} | (d) θ/(γτ̄) in [0.5,2]: {int(((r >= .5) & (r <= 2)).sum())}/{len(v)}, "
              f"median {np.median(r):.3g} [{r.min():.2g}, {r.max():.2g}] | edge optima {int(edge.sum())}")
