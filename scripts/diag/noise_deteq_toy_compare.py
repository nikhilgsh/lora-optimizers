"""Predict the damping toy's error-vs-delta curves (scripts/diag/damping_toy.py) with lora_playground.noise_deteq.

Per side of the toy JSON: T's spectrum and (ca, cb) from --spectra (scripts/diag/noise_deteq_toy_spectra.py), T_ref =
ca T + cb I, gamma = 1 / mult, r = the momenta's row count (the LoRA rank, 256).  Reports the predicted J over the toy's delta grid (Frobenius and
T_ref-weighted, the toy's two geometries), the predicted delta* (continuous) vs the toy's grid argmin, delta_polon and
the Ledoit-Wolf level.  With --moms (the extraction's npz, momenta in T's eigenbasis) and d <= --mc_max_d it also runs
a CPU Monte Carlo on the same spectrum with Gaussian momenta and with the real momenta, separating the deterministic
equivalent's error from the real-momentum offset.

    python scripts/diag/noise_deteq_toy_compare.py --spectra s.npz --toy results/oracle_window/damping_toy_step8000.json \
        --out results/noise_deteq/toy_compare_step8000.json [--moms moms.npz]
"""
import argparse
import json
import os
import time

import numpy as np

from lora_playground.noise_deteq import delta_star, ledoit_wolf_delta, noise_deteq, noise_mc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spectra", required=True)
    ap.add_argument("--toy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--moms", default=None)
    ap.add_argument("--mc_max_d", type=int, default=2048)
    ap.add_argument("--sides", default=None, help="comma list of <layer>.<module>.<side> (default: all)")
    a = ap.parse_args()
    t0 = time.time()
    sp = np.load(a.spectra)
    mo = np.load(a.moms) if a.moms else None
    toy = json.load(open(a.toy))
    deltas = toy["deltas"]
    out = []
    for row in toy["rows"]:
        key = f"{row['layer']}.{row['module']}.{row['side']}"
        if a.sides and key not in a.sides.split(","):
            continue
        lam_raw = sp[f"{key}|lam"]
        ca, cb = sp[f"{key}|cacb"]
        lam = np.clip(lam_raw, 0.0, None)          # the toy's sampler uses T's clamped square root
        tref = ca * lam_raw + cb
        d = lam.size
        r = int(sp[f"{key}|r"])                    # momentum rows (LoRA rank)
        res = dict(side=key, d=d, delta_polon=row["delta_polon"], delta_ref=float(cb / (ca * lam.mean())), mults={})
        for mult, grid in row["grid"].items():
            g = 1.0 / float(mult)
            pred = {geo: [noise_deteq(lam, tref, g, dl, r, geo).J for dl in deltas] for geo in ("fro", "tref")}
            toyc = {"fro": [x["fro"] for x in grid], "tref": [x["T"] for x in grid]}
            ent = dict(gamma=g, pred=pred, toy=toyc, delta_lw=ledoit_wolf_delta(lam, g))
            for geo in ("fro", "tref"):
                ds0, _ = delta_star(lam, tref, g, geo, small_r=True, lo=1e-6, hi=10.0)
                ent[f"dstar_pred_small_r_{geo}"] = ds0
                ds, js = delta_star(lam, tref, g, geo, small_r=False, r=r, lo=1e-5, hi=10.0, n_grid=15, refine=15)
                i = int(np.argmin(toyc[geo]))
                ent[f"dstar_pred_{geo}"], ent[f"J_pred_star_{geo}"] = ds, js
                ent[f"dstar_toy_{geo}"], ent[f"J_toy_star_{geo}"] = deltas[i], toyc[geo][i]
                ip = int(np.argmin(pred[geo]))
                ent[f"dstar_predgrid_{geo}"] = deltas[ip]
            if mo is not None and d <= a.mc_max_d:
                Mreal = mo[f"{key}|moms_eig"].astype(np.float64)
                mcg = noise_mc(lam, tref, g, deltas, Mreal.shape[1], n_S=2, n_G=16, seed=1, geometries=("fro", "tref"))
                mcr = noise_mc(lam, tref, g, deltas, Mreal.shape[1], n_S=2, seed=2, geometries=("fro", "tref"),
                               momenta=Mreal)
                ent["mc_gauss"] = {geo: [mcg[dl][geo] for dl in deltas] for geo in ("fro", "tref")}
                ent["mc_real"] = {geo: [mcr[dl][geo] for dl in deltas] for geo in ("fro", "tref")}
            res["mults"][mult] = ent
            print(json.dumps(dict(side=key, d=d, gamma=g, d_polon=round(row["delta_polon"], 5),
                                  dstar_toy=(ent["dstar_toy_fro"], ent["dstar_toy_tref"]),
                                  dstar_pred=(round(ent["dstar_pred_fro"], 4), round(ent["dstar_pred_tref"], 4)),
                                  toy_T=[round(x, 3) for x in toyc["tref"]], pred_T=[round(x, 3) for x in pred["tref"]],
                                  gauss_T=[round(x, 3) for x in ent["mc_gauss"]["tref"]] if "mc_gauss" in ent else None,
                                  real_T=[round(x, 3) for x in ent["mc_real"]["tref"]] if "mc_real" in ent else None)),
                  flush=True)
        out.append(res)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(dict(spectra=a.spectra, toy=a.toy, deltas=deltas, rows=out), open(a.out, "w"), indent=1)
    print(f"NOISE_DETEQ_TOY_OK sides {len(out)} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
