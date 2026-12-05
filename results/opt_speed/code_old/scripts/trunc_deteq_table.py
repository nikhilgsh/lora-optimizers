"""Markdown tables for docs/notes/trunc_deteq.md from results/trunc_deteq/{synthetic,toy,filler}.json.

    python scripts/trunc_deteq_table.py --dir results/trunc_deteq
"""
import argparse
import json
import os

import numpy as np


def synthetic(rows):
    print("| spectrum | γ | rule | max \\|ΔJ_T\\| | max \\|ΔJ_F\\| |")
    print("|---|---|---|---|---|")
    for sp in ("power", "lognormal"):
        for g in sorted({r["gamma"] for r in rows}, reverse=True):
            rr = [r for r in rows if r["spectrum"] == sp and r["gamma"] == g]
            for rule in ("kl", "top", "dense"):
                dT = max(abs(r[f"{rule}_pred_T"] - r[f"{rule}_mc_T"]) for r in rr)
                dF = max(abs(r[f"{rule}_pred_F"] - r[f"{rule}_mc_F"]) for r in rr)
                print(f"| {sp} | {g:g} | {rule} | {dT:.4f} | {dF:.4f} |")
    print()
    print("Curves, power law, T-weighted. pred = small-r theory; MC = small-r on sampled S; MC_r = finite r = d/8 on the "
          "realised A; nys: surrogate pred / MC / MC_r.")
    print()
    print("| γ | δ | kl pred / MC / MC_r | top pred / MC / MC_r | dense pred / MC / MC_r | nys sur / MC / MC_r |")
    print("|---|---|---|---|---|---|")
    for g in sorted({r["gamma"] for r in rows}, reverse=True):
        for r in rows:
            if r["spectrum"] != "power" or r["gamma"] != g:
                continue
            cells = []
            for rule in ("kl", "top", "dense"):
                cells.append(f"{r[f'{rule}_pred_T']:.3f} / {r[f'{rule}_mc_T']:.3f} / {r[f'{rule}_mc_T_r']:.3f}")
            cells.append(f"{r['nys_sur_pred_T']:.3f} / {r['nys_mc_T']:.3f} / {r['nys_mc_T_r']:.3f}")
            print(f"| {g:g} | {r['delta']:g} | " + " | ".join(cells) + " |")


def toy(rows):
    print("| side | n/d | δ | kl pred / toy trunc | top pred | dense pred / toy | nys sur / toy nys |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        if r["delta"] not in (1e-4, 1e-2, 0.1):
            continue
        print(f"| {r['side']} | {r['mult']:g} | {r['delta']:g} | {r['kl_pred_T']:.3f} / {r['toy_trunc_T']:.3f} | "
              f"{r['top_pred_T']:.3f} | {r['dense_pred_T']:.3f} / {r['toy_dense_T']:.3f} | "
              f"{r['nys_sur_pred_T']:.3f} / {r['toy_nys_T']:.3f} |")
    # delta-dependence agreement: correlation over delta of pred vs toy, per (side, mult)
    print()
    print("| side | n/d | corr_δ(kl pred, toy trunc) | range kl pred | range toy trunc | corr_δ(nys sur, toy nys) |")
    print("|---|---|---|---|---|---|")
    keys = sorted({(r["side"], r["mult"]) for r in rows})
    for key in keys:
        rr = [r for r in rows if (r["side"], r["mult"]) == key]
        a = np.array([r["kl_pred_T"] for r in rr])
        b = np.array([r["toy_trunc_T"] for r in rr])
        c_ = np.array([r["nys_sur_pred_T"] for r in rr])
        e = np.array([r["toy_nys_T"] for r in rr])
        cc = lambda x, y: np.corrcoef(x, y)[0, 1] if x.std() > 1e-9 and y.std() > 1e-9 else float("nan")  # noqa: E731
        print(f"| {key[0]} | {key[1]:g} | {cc(a, b):.2f} | {a.max() - a.min():.3f} | {b.max() - b.min():.3f} | "
              f"{cc(c_, e):.2f} |")


def filler(rows):
    print("| spectrum | γ | δ | rule | J_T at z/c = 0.25, 0.5, 0.75, 1, 1.5, 2 (pred) | max \\|pred − MC\\| |")
    print("|---|---|---|---|---|---|")
    groups = sorted({(r["spectrum"], r["gamma"], r["delta"], r["rule"]) for r in rows}, key=str)
    for gkey in groups:
        rr = sorted([r for r in rows if (r["spectrum"], r["gamma"], r["delta"], r["rule"]) == gkey],
                    key=lambda r: r["z_over_c"])
        vals = ", ".join(f"{r['pred_T']:.3f}" for r in rr)
        err = max(max(abs(r["pred_T"] - r["mc_T"]), abs(r["pred_F"] - r["mc_F"])) for r in rr)
        print(f"| {gkey[0]} | {gkey[1]:g} | {gkey[2]:g} | {gkey[3]} | {vals} | {err:.4f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/trunc_deteq")
    a = ap.parse_args()
    for name, fn in (("synthetic", synthetic), ("toy", toy), ("filler", filler)):
        p = os.path.join(a.dir, f"{name}.json")
        if os.path.exists(p):
            print(f"\n### {name}\n")
            fn(json.load(open(p))["rows"])


if __name__ == "__main__":
    main()
