"""Per-metric noise loss L_noise from the cross-fit SLQ of mspec_wrap.py (lanczos mode), and paired differences.

Per probe (seed s, metric R, GN sets A = [0,k), B = [k,2k)): the Lanczos basis Q of M_A from the Rademacher start, and
T_B = Q^T M_B Q. Cross-fit rule: nodes = eig(T_B[:m,:m]), weights = (first component)^2, counts = D * weights. f is
applied exactly to the nodes: sum F = sum_nodes D w F(z), F(z) = z^2 phi(z), z = zfac * lambda;
L_noise = (c_1 / S^2) / (8 N_tok) * sum F (theta_derivation.md (1)). m = 20 and m = 40 by truncating the stored
tridiagonal and T_B (a truncated run IS the shorter run: same Krylov basis).
Paired: Delta L(R - polon) per seed, mean and SE over the seeds both metrics have.
usage: python slq_trf.py <k> [--dir results/m_spectrum]
"""
# SPLIT: n/a, reads cross-fit quadratures already built on disjoint GN sets (A selects the basis, B evaluates)
import argparse
import glob
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("nm", os.path.join(HERE, "..", "nonmyopic", "nm.py"))
nm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nm)

ap = argparse.ArgumentParser()
ap.add_argument("k", type=int)
ap.add_argument("--dir", default=HERE)
a = ap.parse_args()

rows = {}                                   # (metric, seed) -> {m: (L_cross, L_in, trM_B)}
for f in sorted(glob.glob(os.path.join(a.dir, f"k{a.k}_*.json"))):
    if f.endswith("_dry.json") or "_trf" in f:
        continue
    r = json.load(open(f))
    if r.get("k") != a.k or "probes" not in r:
        continue
    zf, D, Lf = r["zfac"], r["D"], r["c1_over_S2"] / (8 * r["ntok_step"])
    for p in r["probes"]:
        key = (r["metric"], p["seed"])
        al, be, TB = np.array(p["alpha"]), np.array(p["beta"]), np.array(p["TB"])
        out = {}
        for m in (20, 40):
            if m > p["m"]:
                continue
            e, U = np.linalg.eigh(TB[:m, :m])
            z = np.clip(e, 0, None) * zf
            Lc = Lf * float((D * U[0] ** 2 * z * z * nm.phi(z)).sum())
            TA = np.diag(al[:m]) + np.diag(be[:m - 1], 1) + np.diag(be[:m - 1], -1)
            ea, Ua = np.linalg.eigh(TA)
            za = np.clip(ea, 0, None) * zf
            Li = Lf * float((D * Ua[0] ** 2 * za * za * nm.phi(za)).sum())
            out[m] = (Lc, Li)
        out["trM_B"] = p["hutch_B"]
        out["trM_A"] = p["hutch_A"]
        out["file"] = os.path.basename(f)
        if key in rows:
            assert rows[key]["file"] == out["file"], f"duplicate probe {key}: {rows[key]['file']} and {out['file']}"
        rows[key] = out

metrics = sorted({m for m, _ in rows}, key=lambda x: ("polon", "polon_d8", "I").index(x))
ms = lambda x: (float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan"))
summary = {"k": a.k, "per_metric": {}, "paired": {}}
print(f"k = {a.k}: L_noise (cross-fit SLQ, f exact on the nodes); in-sample rule in brackets")
for R in metrics:
    seeds = sorted(s for m, s in rows if m == R)
    L20 = [rows[(R, s)][20][0] for s in seeds]
    I20 = [rows[(R, s)][20][1] for s in seeds]
    tr = [rows[(R, s)]["trM_B"] for s in seeds]
    m20, se20 = ms(L20)
    print(f"  {R:9s} seeds {seeds}: L_noise(m=20) {m20:.4e} +- {se20:.1e}  per-probe {np.round(L20, 5).tolist()}  "
          f"[in-sample {np.mean(I20):.3e}]  tr M_B {np.mean(tr):.4e}")
    s40 = [s for s in seeds if 40 in rows[(R, s)]]
    for s in s40:
        print(f"      seed {s}: L(m=20) {rows[(R, s)][20][0]:.4e}  L(m=40) {rows[(R, s)][40][0]:.4e}")
    summary["per_metric"][R] = {"seeds": seeds, "L20": L20, "L20_mean": m20, "L20_se": se20, "L_in20": I20,
                                "trM_B": tr, "L40": {s: rows[(R, s)][40][0] for s in s40}}
for R in metrics:
    if R == "polon":
        continue
    seeds = sorted(s for m, s in rows if m == R and ("polon", s) in rows)
    if not seeds:
        continue
    d20 = [rows[(R, s)][20][0] - rows[("polon", s)][20][0] for s in seeds]
    m, se = ms(d20)
    print(f"  Delta L({R} - polon) m=20: {m:+.4e} +- {se:.1e} over seeds {seeds}; per-seed {np.round(d20, 5).tolist()}")
    both40 = [s for s in seeds if 40 in rows[(R, s)] and 40 in rows[("polon", s)]]
    d40 = {s: rows[(R, s)][40][0] - rows[("polon", s)][40][0] for s in both40}
    for s in both40:
        print(f"      seed {s}: Delta(m=20) {rows[(R, s)][20][0] - rows[('polon', s)][20][0]:+.4e}  "
              f"Delta(m=40) {d40[s]:+.4e}")
    summary["paired"][R] = {"seeds": seeds, "d20": d20, "mean": m, "se": se, "d40": d40}
json.dump(summary, open(os.path.join(a.dir, f"slq_trf_k{a.k}.json"), "w"), indent=1)
