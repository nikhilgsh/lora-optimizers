"""Leakage block summary (leak.jsonl from leak.py). usage: python aggregate_leak.py
Quantities (θ in units of τ̄; γ = d/n_eff):
  ss/sb/bb   shares of ‖E‖²_F in spike-spike / spike-bulk (both off-diagonal blocks) / bulk-bulk, T̄ basis
  L, c_leak  Σ_{s≤k}‖P_b û_s‖², and Σ_s t̂_s‖P_b û_s‖² / tr(P_b T̄ P_b)
  abs/rel    θ* of ‖P_b[(T̂+θ)⁻¹ - T̄⁻¹]P_b‖² and its T̄_b^{1/2}-whitened version; 'full' = unrestricted (k = 0)
  *_cal      × the one-step truth-noise calibration factor (truth_noise.jsonl; derived for the one-step objective,
             applied here as an approximation)
  band       share of the loss at θ* from rows in the top k_flat / middle / bottom 10% of T̄'s eigenvalues
"""
import json
import os

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
BASIN = (0.028, 0.1125)
R = {}
for l in open(os.path.join(HERE, "leak.jsonl")):
    x = json.loads(l); R[x["side"]] = x
R = sorted(R.values(), key=lambda x: (x["d"], x["side"]))
CAL = {}
for l in open(os.path.join(HERE, "truth_noise.jsonl")):
    c = json.loads(l); CAL[c["side"]] = c["cal"]
print(f"sides: {len(R)}")
ds = np.array([x["d"] for x in R])
g = np.array([x["by_s"]["1"]["gamma"] for x in R])


def med(v, d):
    return np.median(v[ds == d])


print("\n1. noise shares of ‖E‖²_F, per-d medians [min, max]")
for lab in ("flat", "k64"):
    for q in ("ss", "sb", "bb"):
        v = np.array([x["shares"][lab][q] for x in R])
        print(f"   k={lab:4s} {q}: " + ", ".join(f"d={d}: {med(v, d):.3f}" for d in sorted(set(ds)))
              + f"  [{v.min():.3f}, {v.max():.3f}]; sides with sb > 0.5: {int((v > 0.5).sum()) if q == 'sb' else '-'}")
print("   k_flat medians: " + ", ".join(f"d={d}: {med(np.array([x['k_flat'] for x in R]), d):.0f}" for d in sorted(set(ds))))

print("\n2. eigenvector leakage, per-d medians [min, max]")
for lab in ("flat", "k64"):
    for q in ("L", "c_leak"):
        v = np.array([x["by_s"]["1"][lab][q] for x in R])
        print(f"   k={lab:4s} {q:6s}: " + ", ".join(f"d={d}: {med(v, d):.3g}" for d in sorted(set(ds)))
              + f"  [{v.min():.3g}, {v.max():.3g}]")

print("\n3. inverse-ridge θ*/τ̄")
for lab in ("flat", "k64", "full"):
    for kind in ("abs", "rel"):
        v = np.array([x["by_s"]["1"][lab]["th_" + kind] for x in R])
        v8 = np.array([x["by_s"]["8"][lab]["th_" + kind] for x in R])
        vc = v * np.array([CAL[x["side"]] for x in R])
        edge = sum(x["by_s"]["1"][lab][kind + "_edge"] or x["by_s"]["8"][lab][kind + "_edge"] for x in R)
        r = v / g; rc = vc / g
        ex = np.log(v / v8) / np.log(8)
        m = {d: med(v, d) for d in sorted(set(ds))}; mc = {d: med(vc, d) for d in sorted(set(ds))}
        print(f"   {lab}/{kind}: medians " + ", ".join(f"{d}: {m[d]:.3g}" for d in m)
              + " | cal " + ", ".join(f"{d}: {mc[d]:.3g}" for d in mc)
              + f" | (a) {BASIN[0] <= m[2048] <= BASIN[1]} (cal {BASIN[0] <= mc[2048] <= BASIN[1]})"
              f" | (b) Spearman(θ,d) {spearmanr(v, ds)[0]:.2f}"
              f" | (c) {int((v8 < v).sum())}/{len(v)}, slope {np.median(ex):.3g}"
              f" | (d) in [0.5,2]: {int(((r >= .5) & (r <= 2)).sum())}/{len(v)} (cal {int(((rc >= .5) & (rc <= 2)).sum())}),"
              f" θ/(γτ̄) median {np.median(r):.3g} (cal {np.median(rc):.3g}) | edge {edge}")
        bands = [x["by_s"]["1"][lab][kind + "_band"] for x in R]
        print("      band shares at θ* (median d=2048 / d=8192): " + ", ".join(
            f"{b}: {np.median([bb[b] for bb, d in zip(bands, ds) if d == 2048]):.2f} / "
            f"{np.median([bb[b] for bb, d in zip(bands, ds) if d == 8192]):.2f}" for b in bands[0]))
print("\nper-side (s=1): side d γ k_flat sb(flat) c_leak(flat) flat_abs flat_rel full_abs full_rel")
for x, gg in zip(R, g):
    o = x["by_s"]["1"]
    print(f"   {x['side'].replace('model.layers.', 'L'):28s}{x['d']:6d}{gg:8.3g}{x['k_flat']:6d}{x['shares']['flat']['sb']:8.3f}"
          f"{o['flat']['c_leak']:9.3g}{o['flat']['th_abs']:10.3g}{o['flat']['th_rel']:10.3g}{o['full']['th_abs']:10.3g}"
          f"{o['full']['th_rel']:10.3g}")
