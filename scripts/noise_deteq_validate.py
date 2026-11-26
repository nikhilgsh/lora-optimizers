"""Monte Carlo validation of lora_playground.noise_deteq on synthetic spectra, and the predicted delta*(gamma) law.

Cells: spectrum in {powerlaw lam_i = i^-1, lognormal lam_i = exp(z_i), z ~ N(0, 1)} (normalised to mean 1),
T_ref = T + cb I with cb = 0.01 (reference damped like polon's diagonal, relative level 0.01), d in {256, 512, 1024},
gamma = d / n in {4, 1, 1/4, 1/16}, delta in {1e-3, 1e-2, 0.1, 1}, r = 8; plus r = d / 8 at d = 512.
Prints markdown tables and writes JSON.

    python scripts/noise_deteq_validate.py --out results/noise_deteq/validate.json
"""
import argparse
import json
import os
import time

import numpy as np

from lora_playground.noise_deteq import (
    GEOMETRIES,
    delta_star,
    delta_star_small_gamma,
    j_small_r,
    ledoit_wolf_delta,
    noise_deteq,
    noise_mc,
)


def spectrum(kind, d, seed=0):
    if kind == "powerlaw":
        lam = np.arange(1, d + 1, dtype=np.float64) ** -1.0
    elif kind == "lognormal":
        lam = np.exp(np.random.default_rng(seed).standard_normal(d))
    else:
        raise ValueError(kind)
    return lam / lam.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dims", default="256,512,1024")
    ap.add_argument("--gammas", default="4,1,0.25,0.0625")
    ap.add_argument("--deltas", default="1e-3,1e-2,0.1,1")
    ap.add_argument("--fine_deltas", default="1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,0.1,0.3,1,3,10")
    a = ap.parse_args()
    t0 = time.time()
    dims = [int(x) for x in a.dims.split(",")]
    gammas = [float(x) for x in a.gammas.split(",")]
    deltas = [float(x) for x in a.deltas.split(",")]
    cb = 0.01
    rows = []
    print("| spectrum | d | r | γ | δ | J_MC fro | J_pred fro | J_MC tref | J_pred tref | Jw_MC tref | Jw_pred tref |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for kind in ("powerlaw", "lognormal"):
        for d in dims:
            lam = spectrum(kind, d)
            tref = lam + cb
            for r in ([8, d // 8] if d == 512 else [8]):
                for g in gammas:
                    nS, nG = (6, 16) if d <= 256 else ((4, 8) if d <= 512 else (2, 8))
                    mc = noise_mc(lam, tref, g, deltas, r, n_S=nS, n_G=nG, seed=d + r)
                    for dl in deltas:
                        p = {geo: noise_deteq(lam, tref, g, dl, r, geo) for geo in GEOMETRIES}
                        row = dict(spectrum=kind, d=d, r=r, gamma=g, delta=dl, mc=mc[dl],
                                   pred={geo: dict(J=p[geo].J, J_small_r=p[geo].J_small_r) for geo in GEOMETRIES})
                        rows.append(row)
                        m = mc[dl]
                        print(f"| {kind} | {d} | {r} | {g:g} | {dl:g} | {m['fro']:.4f} ± {m['fro_se']:.4f} | "
                              f"{p['fro'].J:.4f} | {m['tref']:.4f} ± {m['tref_se']:.4f} | {p['tref'].J:.4f} | "
                              f"{m['Jw_tref']:.4f} | {p['tref'].J_small_r:.4f} |", flush=True)
    err = {geo: max(abs(x["mc"][geo] - x["pred"][geo]["J"]) for x in rows) for geo in GEOMETRIES}
    for d in dims:
        e = max(abs(x["mc"]["tref"] - x["pred"]["tref"]["J"]) for x in rows if x["d"] == d)
        print(f"max |J_MC - J_pred| (tref) at d = {d}: {e:.4f}")
    print("max |J_MC - J_pred| per geometry:", {k: round(v, 4) for k, v in err.items()})

    # delta* on a fine grid at d = 512, r = 8: MC argmin vs predicted (small-r and finite-r)
    fine = [float(x) for x in a.fine_deltas.split(",")]
    dstar = []
    print("\n| spectrum | γ | geometry | δ*_MC (grid) | δ*_pred | J_MC(δ*_MC) | J_pred(δ*_pred) | δ_LW |")
    print("|---|---|---|---|---|---|---|---|")
    for kind in ("powerlaw", "lognormal"):
        lam = spectrum(kind, 512)
        tref = lam + cb
        for g in gammas:
            mc = noise_mc(lam, tref, g, fine, 8, n_S=4, n_G=8, seed=7)
            for geo in ("fro", "tref"):
                i = int(np.argmin([mc[x][geo] for x in fine]))
                ds, js = delta_star(lam, tref, g, geo, small_r=False, r=8, lo=1e-5, hi=30, n_grid=29, refine=25)
                dstar.append(dict(spectrum=kind, gamma=g, geometry=geo, mc_curve=[mc[x][geo] for x in fine],
                                  pred_curve=[noise_deteq(lam, tref, g, x, 8, geo).J for x in fine],
                                  dstar_mc=fine[i], dstar_pred=ds, J_mc=mc[fine[i]][geo], J_pred=js,
                                  delta_lw=ledoit_wolf_delta(lam, g)))
                print(f"| {kind} | {g:g} | {geo} | {fine[i]:g} | {ds:.3g} | {mc[fine[i]][geo]:.4f} | {js:.4f} | "
                      f"{ledoit_wolf_delta(lam, g):.3g} |", flush=True)

    law = law_table(cb)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(cb=cb, rows=rows, dstar=dstar, law=law,
                   max_err=err), open(a.out, "w"), indent=1, default=float)
    print(f"NOISE_DETEQ_VALIDATE_OK cells {len(rows)} wall {time.time() - t0:.0f}s")


def law_table(cb, d=1024):
    """delta*(gamma), small r, T_ref-weighted, for T_ref = T and T_ref = T + cb I; vs the small-gamma asymptote
    (T_ref = T only) and the Ledoit-Wolf level, with the error paid at delta_LW."""
    law = []
    gl = np.geomspace(1 / 256, 16, 17)
    print("\n| spectrum | cb | γ | δ*_pred | J* | δ*_asym | δ_LW | J(δ_LW) |")
    print("|---|---|---|---|---|---|---|---|")
    for kind in ("powerlaw", "lognormal"):
        lam = spectrum(kind, d)
        for cbx in (0.0, cb):
            tref = lam + cbx
            for g in gl:
                ds, js = delta_star(lam, tref, g, "tref", small_r=True, lo=1e-7, hi=1e3)
                lw = ledoit_wolf_delta(lam, g)
                asym = delta_star_small_gamma(lam, g) if cbx == 0 else float("nan")
                jlw = j_small_r(lam, tref, g, lw, "tref")
                law.append(dict(spectrum=kind, cb=cbx, gamma=float(g), dstar=ds, J=js, dstar_asym=asym, delta_lw=lw,
                                J_at_lw=jlw))
                print(f"| {kind} | {cbx:g} | {g:.4g} | {ds:.4g} | {js:.4f} | {asym:.4g} | {lw:.4g} | {jlw:.4f} |",
                      flush=True)
    return law


if __name__ == "__main__":
    main()
