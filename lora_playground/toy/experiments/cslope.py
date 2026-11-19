"""c-slope gap of the floor relation (3) of sstar_rank_invariance.md, read from rank_noise --drain_steps runs.

Per rank r and step size S (the merged-step Frobenius norm, held fixed every step by the `frob` rescale of rank_noise):
    F(r, S) = L_T - L_drain                floor: population loss at step T minus after the drain at S/10
    N(r, S) = N_drain                      E<xi, u - u_bar> at the drained state, step size S, buffer resampled
    c(r, S) = F / ((S/4) N)                the constant of (3); (3) says c = 1
    s_c(r)  = [ln c(r, S2) - ln c(r, S1)] / ln(S2/S1)
    delta   = s_c(r_hi) - s_c(r_lo)
S1 (with --offset 0) is the grid point nearest the geometric mean over ranks of the per-rank S_F* (the S shared by all ranks, as
floor_bands.py and the Llama protocol), and S2 = grid[i1 + gap] (gap 2 gives S2/S1 = 1.468 on the default 25-point
grid, against 0.051/0.036 = 1.417 on Llama). Each seed draws its own instance; s_c and delta are taken within a seed
(paired), and the reported SE is the standard error of the mean over seeds (ddof 1).
delta_fit is the all-rank variant: least-squares slope of s_c on ln r times ln(r_hi / r_lo).
Also reported: nu(r) = d ln F / d ln S and the slope of ln N over the same pair, so that s_c = nu - 1 - slope(N).

Usage: python scripts/toy/toy.py cslope --runs <tag>=<glob of seed JSONs>:<batch> [...] --out results/toy_cslope/deltas.json
"""
import argparse
import glob
import json
import math
import os
import subprocess

import numpy as np


def seed_readout(d, batch, r_lo, r_hi, gap, offset=0):
    Sg = np.asarray(d["S_grid"]); rows = d["batches"][batch]["rows"]
    ranks = sorted(int(r) for r in rows)
    i1 = int(np.argmin(np.abs(np.log(Sg) - np.mean([math.log(rows[str(r)]["SF_star"]) for r in ranks])))) + offset
    i2 = i1 + gap
    if i1 < 0:
        raise ValueError("S1 below grid")
    if i2 >= len(Sg):
        raise ValueError("S2 beyond grid")
    lnS = math.log(Sg[i2] / Sg[i1])
    out = {"S": [float(Sg[i1]), float(Sg[i2])], "c": {}, "F": {}, "N": {}, "s_c": {}, "nu": {}, "s_N": {}}
    for r in ranks:
        p = rows[str(r)]["per_S"]
        F = np.asarray(p["L_T"]) - np.asarray(p["L_drain"]); N = np.asarray(p["N_drain"])
        c = F / (Sg / 4 * N)
        out["c"][r] = [float(c[i1]), float(c[i2])]; out["F"][r] = [float(F[i1]), float(F[i2])]
        out["N"][r] = [float(N[i1]), float(N[i2])]
        ok = F[i1] > 0 and F[i2] > 0 and N[i1] > 0 and N[i2] > 0
        lg = lambda x, y: math.log(y / x) / lnS if ok else float("nan")
        out["s_c"][r] = lg(c[i1], c[i2]); out["nu"][r] = lg(F[i1], F[i2]); out["s_N"][r] = lg(N[i1], N[i2])
    out["delta"] = out["s_c"][r_hi] - out["s_c"][r_lo]
    # all-rank version: least-squares slope of s_c on ln r, scaled to the same rank ratio r_hi / r_lo
    sc = np.array([out["s_c"][r] for r in ranks])
    out["delta_fit"] = (float(np.polyfit(np.log(ranks), sc, 1)[0] * math.log(r_hi / r_lo))
                        if np.all(np.isfinite(sc)) else float("nan"))
    return out, ranks


def mse(v):
    v = np.asarray(v, float)
    if not np.all(np.isfinite(v)):
        return float("nan"), float("nan")
    return float(v.mean()), (float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan"))


def readout(tag, pattern, batch, r_lo, r_hi, gap, offset=0):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    per, ranks = [], None
    for f in files:
        d = json.load(open(f)); o, ranks = seed_readout(d, batch, r_lo, r_hi, gap, offset); o["file"] = f; per.append(o)
    a = json.load(open(files[0]))["args"]
    agg = lambda key: {r: mse([o[key][r] for o in per]) for r in ranks}
    dm, dse = mse([o["delta"] for o in per]); dfm, dfse = mse([o["delta_fit"] for o in per])
    nus = np.array([[o["nu"][r] for r in ranks] for o in per])
    calib = bool(np.all(np.isfinite(nus)) and np.all((nus > 0.5) & (nus < 2.0)))
    return {
        "config": tag, "batch": batch, "S1_offset": offset, "ranks": [r_lo, r_hi], "all_ranks": ranks,
        "family": "F14 rank_noise linear toy, frob merged step (" + ("normalised SGD on factors" if a.get("dir") == "sgd"
                                                                      else "polar factor directions") + ")",
        "toy_args": a,
        "step_sizes_per_seed": [o["S"] for o in per], "S2_over_S1": per[0]["S"][1] / per[0]["S"][0],
        "c_per_seed": [{str(r): o["c"][r] for r in ranks} for o in per],
        "c_mean": {str(r): [float(np.mean([o["c"][r][j] for o in per])) for j in (0, 1)] for r in ranks},
        "F_mean": {str(r): [float(np.mean([o["F"][r][j] for o in per])) for j in (0, 1)] for r in ranks},
        "N_mean": {str(r): [float(np.mean([o["N"][r][j] for o in per])) for j in (0, 1)] for r in ranks},
        "s_c": {str(r): v for r, v in agg("s_c").items()},          # [mean, se]
        "nu": {str(r): v for r, v in agg("nu").items()},
        "s_N": {str(r): v for r, v in agg("s_N").items()},
        "calibration_pass": calib,
        "calibration_rule": "F > 0 and N > 0 at both S for every rank and seed, and nu = dlnF/dlnS in (0.5, 2)",
        "delta_per_seed": [o["delta"] for o in per], "delta": dm, "delta_se": dse,
        "delta_fit_per_seed": [o["delta_fit"] for o in per], "delta_fit": dfm, "delta_fit_se": dfse,
        "se_method": "SEM over seeds (ddof 1); each seed is an independent instance + trajectory, delta paired within seed",
        "n_seeds": len(per), "files": files,
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="tag=glob:batch")
    p.add_argument("--r_lo", type=int, default=4); p.add_argument("--r_hi", type=int, default=64)
    p.add_argument("--gap", type=int, default=2, help="S2 = grid[i1 + gap]")
    p.add_argument("--offset", type=int, default=0, help="S1 = grid[i_shared + offset] (sensitivity to placement)")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    res = []
    for spec in a.runs:
        tag, rest = spec.split("=", 1); pat, batch = rest.rsplit(":", 1)
        o = readout(tag, pat, batch, a.r_lo, a.r_hi, a.gap, a.offset)
        o["command"] = "python scripts/toy/toy.py cslope " + " ".join(argv if argv is not None else __import__("sys").argv[2:])
        o["git_commit"] = commit
        res.append(o)
        sc = " ".join(f"r{r} {o['s_c'][str(r)][0]:+.2f}±{o['s_c'][str(r)][1]:.2f}" for r in o["all_ranks"])
        nu = " ".join(f"{o['nu'][str(r)][0]:.2f}" for r in o["all_ranks"])
        print(f"{tag:28s} calib {o['calibration_pass']}  S2/S1 {o['S2_over_S1']:.3f}  delta {o['delta']:+.3f} ± {o['delta_se']:.3f}  "
              f"fit {o['delta_fit']:+.3f} ± {o['delta_fit_se']:.3f}  "
              f"per seed {np.round(o['delta_per_seed'], 3).tolist()}\n    s_c {sc}\n    nu {nu}  "
              f"c(r_lo) {np.round(o['c_mean'][str(a.r_lo)], 2).tolist()} c(r_hi) {np.round(o['c_mean'][str(a.r_hi)], 2).tolist()}",
              flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
