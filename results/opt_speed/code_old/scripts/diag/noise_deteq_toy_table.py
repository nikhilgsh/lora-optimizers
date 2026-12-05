"""Merge per-side outputs of noise_deteq_toy_compare.py and print the delta* and curve-error tables (markdown).

    python scripts/diag/noise_deteq_toy_table.py results/noise_deteq/toy_sides/*.json --out results/noise_deteq/toy_compare_step8000.json
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, deltas = [], None
    for f in a.files:
        j = json.load(open(f))
        deltas = j["deltas"]
        rows += j["rows"]
    rows.sort(key=lambda r: (int(r["side"].split(".")[0]), r["side"]))
    json.dump(dict(deltas=deltas, rows=rows), open(a.out, "w"), indent=1)
    print("| side | d | γ | δ*_toy fro | δ*_pred fro | δ*_toy T | δ*_pred T | J*_toy T | J*_pred T | max|ΔJ| fro | max|ΔJ| T | max|ΔJ| T (gauss MC) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    per_side = {}
    for r in rows:
        for mult, e in sorted(r["mults"].items(), key=lambda kv: -float(kv[0])):
            dfro = np.max(np.abs(np.array(e["pred"]["fro"]) - e["toy"]["fro"]))
            dT = np.max(np.abs(np.array(e["pred"]["tref"]) - e["toy"]["tref"]))
            dg = (np.max(np.abs(np.array(e["pred"]["tref"]) - e["mc_gauss"]["tref"])) if "mc_gauss" in e else float("nan"))
            per_side.setdefault(r["side"], []).append((dfro, dT))
            print(f"| {r['side']} | {r['d']} | {e['gamma']:g} | {e['dstar_toy_fro']:g} | {e['dstar_pred_fro']:.3g} | "
                  f"{e['dstar_toy_tref']:g} | {e['dstar_pred_tref']:.3g} | {e['J_toy_star_tref']:.3f} | "
                  f"{e['J_pred_star_tref']:.3f} | {dfro:.3f} | {dT:.3f} | {dg:.3f} |")
    print("\n| side | δ_polon | max|J_pred − J_toy| fro | T |")
    print("|---|---|---|---|")
    for r in rows:
        v = np.array(per_side[r["side"]])
        print(f"| {r['side']} | {r['delta_polon']:.4f} | {v[:, 0].max():.3f} | {v[:, 1].max():.3f} |")


if __name__ == "__main__":
    main()
