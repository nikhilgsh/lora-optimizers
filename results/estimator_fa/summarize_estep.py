"""Per-width table of estep_check.py rows: median over sides of each estimator's step error and cosine, PD count, and
the FA refresh stability columns. usage: python summarize_estep.py <rows_dir>"""
import glob
import json
import os
import sys

import numpy as np

rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(sys.argv[1], "model.*.json")))]
ests = list(rows[0]["est"])
for d in sorted({r["d"] for r in rows}):
    R = [r for r in rows if r["d"] == d]
    print(f"\n### d = {d} ({len(R)} sides)")
    print("| estimator | err median [max] | cos median [min] | PD sides |\n|---|---|---|---|")
    for e in ests:
        err = [r["est"][e]["err"] for r in R if r["est"][e]["pd"]]
        cos = [r["est"][e]["cos"] for r in R if r["est"][e]["pd"]]
        pd = sum(r["est"][e]["pd"] for r in R)
        f = (lambda v, g: f"{np.median(v):.3f} [{g(v):.3f}]" if v else "n/a")
        print(f"| {e} | {f(err, max)} | {f(cos, min)} | {pd}/{len(R)} |")
    print("\n| rule | t | min pre-floor Ψ / θ (fa0: / τ̄), median [min] | frac at floor, median [max] | ‖ΔΨ‖/‖Ψ‖ median [max] |")
    print("|---|---|---|---|---|")
    for tag in ("fa_θ", "fa0"):
        for t in (1, 2, 5, 20):
            x = [r["stab"][tag][t - 1] for r in R]
            mp = [y["min_pre_over"] for y in x]
            fr = [y["frac_floor"] for y in x]
            rc = [y["rel_change"] for y in x]
            print(f"| {tag} | {t} | {np.median(mp):.3g} [{min(mp):.3g}] | {np.median(fr):.3f} [{max(fr):.3f}] | "
                  f"{np.median(rc):.2e} [{max(rc):.2e}] |")
