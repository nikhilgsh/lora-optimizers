"""Compact table of summary{_curv}.json (from analyze.py): per state, run kind and signal model, the σ̄ range giving
polon4 < ℓ=1 < cand at T, the gap-matching σ̄ and its gaps, the σ̄ range with a < 0 < b, and the δ-reversal range.
usage: python report.py [curv]"""
import json
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))
curv = sys.argv[1] if len(sys.argv) > 1 else "a3"
ct = "" if curv == "a3" else f"_{curv}"
S = json.load(open(f"{D}/summary{ct}.json"))


def fmt(iv):
    return (",".join(f"[{a},{b}]" for a, b in iv[:3]) + ("…" if len(iv) > 3 else "")) if iv else "none"


print(f"curvature {curv}; gaps ×1e-3 (measured c−ℓ1 0.68, ℓ1−p 0.73); (a,b) ×1e-3 (measured −0.98, +5.66)")
for name, o in S.items():
    for kind in ("switch", "own"):
        nf = o[f"{kind}_noise_final"]
        print(f"{name:11s} {kind:6s} noise-only order {o[f'{kind}_I_rel']['order_at_sigma0']}  "
              f"N_T−N_T(cand) ×1e-3: " + " ".join(f"{R} {1e3 * (nf[R] - nf['cand']):+.2f}" for R in nf))
        for m in ("I_rel", "I_meas", "D_rel", "D_meas"):
            q = o[f"{kind}_{m}"]
            g, ab = q["best_gaps_cl_lp"], q["ab_at_best_gap_sigma"]
            bs = f"{q['best_gap_sigma']:.3g}" if q["best_gap_sigma"] is not None else "-"
            gs = f"{1e3 * g[0]:.2f}/{1e3 * g[1]:.2f}" if g else "-"
            abs_ = f"{1e3 * ab[0]:+.2f},{1e3 * ab[1]:+.2f}" if ab else "-"
            print(f"    {m:6s} order σ̄∈{fmt(q['order_ok_sigma']):28s} best σ̄ {bs:>6s} gaps {gs:>12s}  (a,b) {abs_:>12s}  "
                  f"a<0<b σ̄∈{fmt(q['ab_sign_ok_sigma'])}  δrev σ̄∈{fmt(q['delta_reversal_sigma'])}")
