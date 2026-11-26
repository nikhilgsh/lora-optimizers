"""Validate lora_playground.trunc_deteq (small-r deterministic equivalent of the truncated metric) and run the toy comparison.

    python scripts/trunc_deteq_validate.py synthetic --out results/trunc_deteq/synthetic.json
    python scripts/trunc_deteq_validate.py filler    --out results/trunc_deteq/filler.json
    python scripts/trunc_deteq_validate.py toy --spectra results/noise_deteq/toy_spectra_step8000.npz \
        --toy /mnt/home/nghosh/lora/results/oracle_window/sketch_toy_step8000.json --out results/trunc_deteq/toy.json

synthetic: d = 512, k = 64 (k/d = 1/8 as the toy's 256/2048), ell = 72 (= k + 16 scaled), T_ref = T + 0.01 I, spectra
power law i^-1 and log-normal (sigma 1), mean 1.  For each (gamma, delta): predicted small-r J_T and J_Fro for 'kl', 'top'
(trunc_deteq) and 'dense' (noise_deteq.j_small_r), against a Monte Carlo of the same model (3 draws of S); the MC also
reports the finite-r error (polar_deteq_T on the realised spectrum of A, r = 64) and the Nystrom metric (nys_mc).
Cells run in a process pool (one BLAS thread each).
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

GAMMAS = [4.0, 1.0, 0.25, 0.0625]
DELTAS = [1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]


def spectrum(kind, d):
    if kind == "power":
        lam = 1.0 / np.arange(1, d + 1)
    else:
        lam = np.exp(np.random.default_rng(1).standard_normal(d))
    return np.sort(lam / lam.mean())[::-1]


def syn_cell(args):
    kind, gamma, d, k, ell, r = args
    from lora_playground.noise_deteq import j_small_r
    from lora_playground.trunc_deteq import j_small, nys_mc, nys_traces, trunc_mc, trunc_traces

    lam = spectrum(kind, d)
    tref = lam + 0.01
    t0 = time.time()
    mc = trunc_mc(lam, tref, gamma, DELTAS, k, rules=("kl", "top", "dense"), n_S=3, r=r)
    mcn = nys_mc(lam, tref, gamma, DELTAS, k, ell, n_S=3, r=r)
    rows = []
    for dl in DELTAS:
        row = dict(spectrum=kind, gamma=gamma, delta=dl)
        for rule in ("kl", "top"):
            tr = trunc_traces(lam, tref, gamma, dl, k, rule)
            jT, jF = j_small(tr, tref)
            row[f"{rule}_pred_T"], row[f"{rule}_pred_F"] = jT, jF
            row[f"{rule}_win"] = dict(x_plus=float(tr.window.x_plus), x_minus=float(tr.window.x_minus),
                                      atom_frac=float(tr.window.atom_frac), n_top=float(tr.window.n_top),
                                      n_bot=float(tr.window.n_bot))
        row["dense_pred_T"] = j_small_r(lam, tref, gamma, dl, "tref")
        row["dense_pred_F"] = j_small_r(lam, tref, gamma, dl, "fro")
        trn, nu = nys_traces(lam, tref, gamma, dl, ell)
        row["nys_sur_pred_T"], row["nys_sur_pred_F"] = j_small(trn, tref)
        row["nys_nu"] = nu
        for rule in ("kl", "top", "dense"):
            for g, key in (("T", "JT"), ("F", "JF"), ("T_r", "JT_r")):
                row[f"{rule}_mc_{g}"], row[f"{rule}_mc_{g}_se"] = mc[(dl, rule, key)]
        for g, key in (("T", "JT"), ("F", "JF"), ("T_r", "JT_r")):
            row[f"nys_mc_{g}"], row[f"nys_mc_{g}_se"] = mcn[(dl, "nys", key)]
        rows.append(row)
    print(f"cell {kind} gamma={gamma} done {time.time() - t0:.0f}s", flush=True)
    return rows


def filler_cell(args):
    kind, gamma, dl, zr, d, k = args
    from lora_playground.trunc_deteq import j_small, trunc_mc, trunc_traces

    lam = spectrum(kind, d)
    tref = lam + 0.01
    c = lam.mean() * (1 + dl)
    out = []
    for rule in ("kl", "top"):
        tr = trunc_traces(lam, tref, gamma, dl, k, rule, z_fill=zr * c)
        jT, jF = j_small(tr, tref)
        mc = trunc_mc(lam, tref, gamma, [dl], k, rules=(rule,), n_S=2, z_fill=zr * c)
        out.append(dict(spectrum=kind, gamma=gamma, delta=dl, z_over_c=zr, rule=rule, pred_T=jT, pred_F=jF,
                        mc_T=mc[(dl, rule, "JT")][0], mc_F=mc[(dl, rule, "JF")][0]))
    return out


def toy_cell(args):
    key, lam, cacb, mult, dl, k, ell = args
    from lora_playground.noise_deteq import j_small_r
    from lora_playground.trunc_deteq import j_small, nys_traces, trunc_traces

    lam = np.clip(np.asarray(lam, np.float64), 0, None)
    ca, cb = cacb
    tref = ca * lam + cb
    gamma = 1.0 / mult
    row = dict(side=key, mult=mult, gamma=gamma, delta=dl)
    for rule in ("kl", "top"):
        try:
            tr = trunc_traces(lam, tref, gamma, dl, k, rule)
            row[f"{rule}_pred_T"], row[f"{rule}_pred_F"] = j_small(tr, tref)
        except AssertionError as e:  # report, do not hide
            row[f"{rule}_error"] = str(e)
    row["dense_pred_T"] = j_small_r(lam, tref, gamma, dl, "tref")
    row["dense_pred_F"] = j_small_r(lam, tref, gamma, dl, "fro")
    trn, nu = nys_traces(lam, tref, gamma, dl, ell)
    row["nys_sur_pred_T"], row["nys_sur_pred_F"] = j_small(trn, tref)
    row["nys_nu"] = nu
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["synthetic", "filler", "toy"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--spectra")
    ap.add_argument("--toy")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    d = a.d
    k, ell, r = d // 8, d // 8 + d // 64, d // 8
    if a.mode == "synthetic":
        cells = [(kind, g, d, k, ell, r) for kind in ("power", "lognormal") for g in GAMMAS]
        with Pool(a.procs) as p:
            rows = [x for res in p.map(syn_cell, cells) for x in res]
        meta = dict(d=d, k=k, ell=ell, r=r, tref="T + 0.01 I")
    elif a.mode == "filler":
        cells = [(kind, g, dl, zr, d, k) for kind in ("power", "lognormal") for g in (1.0, 0.0625)
                 for dl in (1e-4, 0.1) for zr in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)]
        with Pool(a.procs) as p:
            rows = [x for res in p.map(filler_cell, cells) for x in res]
        meta = dict(d=d, k=k)
    else:
        sp = np.load(a.spectra, allow_pickle=True)
        toy = json.load(open(a.toy))
        cells, toyrows = [], {}
        for row in toy["rows"]:
            key = f"{row['layer']}.{row['module']}.{row['side']}"
            if f"{key}|lam" not in sp.files:
                continue
            for mult, res in row["grid"].items():
                for e in res:
                    cells.append((key, sp[f"{key}|lam"], tuple(sp[f"{key}|cacb"]), float(mult), e["delta"], row["k"],
                                  row["ell"]))
                    toyrows[(key, float(mult), e["delta"])] = e
        with Pool(a.procs) as p:
            rows = p.map(toy_cell, cells)
        for rr in rows:
            e = toyrows[(rr["side"], rr["mult"], rr["delta"])]
            for m in ("dense", "trunc", "nys", "diag"):
                rr[f"toy_{m}_F"], rr[f"toy_{m}_T"] = e[m]
        meta = dict(note="toy: real diagonal D, real momenta (r = 256); prediction: D = c I, small r")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(meta=meta, rows=rows), open(a.out, "w"), indent=1)
    print(f"TRUNC_DETEQ_VALIDATE_OK mode={a.mode} rows={len(rows)} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
