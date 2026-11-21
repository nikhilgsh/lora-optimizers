"""Phi(r), Psi = 1 - Phi and the rank exponent -r[Psi] = ln(Psi(16)/Psi(256)) / ln 16 for layer-1 mlp.down_proj from a
high-sequence-count spectrum (noise_spectrum_one.py), alone and pooled with the existing base spectra of every other
matrix (noise-share weights w_i = trC_i, as the base_trC fit in noise_penalty_fit.py). Bracket: eig_in (in-sample, upper
on top-k sums) vs eig_cv (cross-validated, lower); eig_mid = their mean.
Usage: python scripts/analysis/l1_down_resolved.py --spec <noise_spectrum_one json> --out results/noise_spectrum/l1_down_resolved.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling scripts, not a package: reuse phi / r_eff / loader
from noise_penalty_fit import PROBE, load_spectra, phi, phibar, r_eff  # noqa: E402

NAME = "model.layers.1.mlp.down_proj"
RANKS = (16, 256)
KEYS = ("eig_in", "eig_mid", "eig_cv")


def neg_r(P16, P256):
    return math.log((1 - P16) / (1 - P256)) / math.log(256 / 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", default="results/noise_spectrum/l1_down_resolved.json")
    a = ap.parse_args()
    sp = json.load(open(a.spec))
    row = sp["rows"][0]; assert row["name"] == NAME
    ei, cv = np.asarray(row["eig_in"]), np.asarray(row["eig_cv"])
    row["eig_mid"] = (0.5 * (ei + cv)).tolist()
    ratio = np.cumsum(cv) / np.cumsum(ei)
    spec = load_spectra(os.getcwd())
    old = spec[NAME]
    names = [m["name"] for m in json.load(open(PROBE.format(r=16)))["per_matrix"]]
    w = [spec[n]["trC"] for n in names]                    # base noise shares, L1 down_proj share from the 1024-seq run
    out = dict(name=NAME, n_seq=sp["n_seq"], halves=sp["halves"], D=row["D"], D_1024=old["D"], trC=row["trC"],
               trC_1024=old["trC"], n_resolved90=row["n_resolved90"], n_resolved90_1024=old["n_resolved90"],
               topk_ratio_cv_over_in={k: float(ratio[k - 1]) for k in (1, 10, 30, 60, 90, 110, 150)},
               r_eff={r: r_eff(r, row["D"]) for r in RANKS}, share=w[names.index(NAME)] / sum(w),
               single={}, single_1024={}, pooled={}, pooled_1024={})
    for key in KEYS:
        P = {r: phi(row[key], row["trC"], row["D"], r) for r in RANKS}
        P0 = {r: phi(old[key], old["trC"], old["D"], r) for r in RANKS}
        out["single"][key] = dict(Phi=P, Psi={r: 1 - P[r] for r in RANKS}, neg_r_Psi=neg_r(P[16], P[256]))
        out["single_1024"][key] = dict(Phi=P0, neg_r_Psi=neg_r(P0[16], P0[256]))
        for tag, rr in (("pooled", row), ("pooled_1024", old)):
            rows = [rr if n == NAME else spec[n] for n in names]
            Pb = {r: phibar(rows, w, r, key) for r in RANKS}
            out[tag][key] = dict(Phi=Pb, Psi={r: 1 - Pb[r] for r in RANKS}, neg_r_Psi=neg_r(Pb[16], Pb[256]))
    out["token_diag"] = sp.get("diag", [])   # TokenDiag in noise_spectrum_one.py: noise shares by token subset, max |h|
    out["spectrum"] = dict(eig_in=row["eig_in"], eig_cv=row["eig_cv"], eig_half_in=row["eig_half_in"])
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "spectrum"}, indent=1))
    print("L1_DOWN_RESOLVED_OK", a.out)


if __name__ == "__main__":
    main()
