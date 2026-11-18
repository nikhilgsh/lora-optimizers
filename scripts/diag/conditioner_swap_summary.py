"""Tables from scripts/diag/conditioner_swap.py: python scripts/diag/conditioner_swap_summary.py <json>"""
import json
import sys

import numpy as np

KEYS = ("dL", "g1", "h_sig", "h_noise", "eta", "dL_sig")


def fmt(t):
    lo, hi = t["boot_lo"], t["boot_hi"]
    ci = f"[{lo:.3f}, {hi:.3f}]" if lo is not None else "[-]"
    return f"{t['mean']:.3f} {ci} reps {t['rep_min']:.3f}-{t['rep_max']:.3f}"


def main():
    d = json.load(open(sys.argv[1]))
    a = d["args"]
    print(f"layers {d['layers']}, build {a['n_build']} draws x {a['reps']} reps, apply {a['n_apply']} draws, "
          f"GN tokens {d['ntok_gn']}; mean [paired bootstrap 95% over apply draws] reps min-max")
    for g, G in d["geoms"].items():
        print(f"\n=== {g} ===")
        for name in ("ratio_128_over_16_uncentered", "ratio_128_over_16_centered", "ratio_centered_over_uncentered_B128",
                     "ratio_centered_over_uncentered_B16"):
            print(f"-- {name}")
            for k in KEYS:
                print(f"   {k:8s} {fmt(G[name][k])}")
        sp = G.get("spectra") or {}
        if sp:
            print("-- Nyström rank-256 eigenvalues (whitened statistic), median over factors of the sorted top 20; "
                  "overlap = share of the whitened ḡ energy in span(U), median over factors")
            for tag, rows in sp.items():
                KA = np.median(np.array([v["KA_top20"] for v in rows.values()]), axis=0)
                KB = np.median(np.array([v["KB_top20"] for v in rows.values()]), axis=0)
                ovA = np.median([v["overlap_A"] for v in rows.values()])
                ovB = np.median([v["overlap_B"] for v in rows.values()])
                print(f"   {tag:16s} A: {' '.join(f'{x:.3g}' for x in KA[:10])} ... {KA[19]:.3g}   overlap_A {ovA:.3f}")
                print(f"   {'':16s} B: {' '.join(f'{x:.3g}' for x in KB[:10])} ... {KB[19]:.3g}   overlap_B {ovB:.3f}")


if __name__ == "__main__":
    main()
