"""Paired Delta L_noise on the SAVED k-context cross-fit rules with z rescaled (CPU only, no new products).

Holds the rule (nodes lambda, weights) of each probe fixed and maps z -> c * zfac * lambda:
  S rescale:  S proportional to peak lr on the linear schedule (metric held), so z scales by lr_new / lr_run.
  nu rescale: the deterministic-equivalent gain of the mean map is homogeneous of degree -1/2 in the momentum noise
              nu Cov / b_seq (precond_sharpness: "The DE gain is homogeneous of degree -1/2 in the noise"), so in the
              noise-dominated limit P_eff, hence z, scales by (nu_run / nu_new)^1/2. An approximation: exact only when the
              signal is negligible in the DE map; the honest exact route is a mean-map rebuild at nu_new.
L_noise = (c_1/S^2)/(8 N_tok) sum D w F(z); c_1/S^2 depends on the schedule shape only, so it does not change.
usage: python slq_rescale.py <k> --lr_new 0.12 --nu_new 0.0706
"""
# SPLIT: n/a, re-evaluates cross-fit quadratures already built on disjoint GN sets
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
ap.add_argument("--lr_new", type=float, default=0.12)
ap.add_argument("--nu_new", type=float, default=0.0706)
ap.add_argument("--m", type=int, default=20)
a = ap.parse_args()

rules, meta = {}, None
for f in sorted(glob.glob(os.path.join(HERE, f"k{a.k}_*.json"))):
    if f.endswith("_dry.json"):
        continue
    r = json.load(open(f))
    if r.get("k") != a.k or "probes" not in r:
        continue
    meta = meta or r
    for p in r["probes"]:
        TB = np.array(p["TB"])[:a.m, :a.m]
        e, U = np.linalg.eigh(TB)
        rules[(r["metric"], p["seed"])] = (np.clip(e, 0, None), U[0] ** 2)
lr_run = meta["lr_now"] / meta["eta_now"]
nu_run, zf, D = meta["nu"], meta["zfac"], meta["D"]
Lf = meta["c1_over_S2"] / (8 * meta["ntok_step"])
cS, cN = a.lr_new / lr_run, (nu_run / a.nu_new) ** 0.5
cases = {"c_as_run": 1.0, "b_S_lr_new_nu_run": cS, "a_S_lr_new_nu_new": cS * cN}
print(f"k {a.k}: lr_run {lr_run:.4g} nu_run {nu_run:.4f}; S factor {cS:.4f}, nu factor {cN:.4f} (approx.)")
out = {}
for name, c in cases.items():
    L = {key: Lf * float((D * w * nm.phi(c * zf * lam) * (c * zf * lam) ** 2).sum()) for key, (lam, w) in rules.items()}
    out[name] = {"z_factor": c}
    for R in ("polon_d8", "I"):
        seeds = sorted(s for m, s in L if m == R and ("polon", s) in L)
        d = np.array([L[(R, s)] - L[("polon", s)] for s in seeds])
        base = np.mean([L[("polon", s)] for s in seeds])
        out[name][R] = {"seeds": seeds, "mean": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))),
                        "polon_L": float(base)}
        print(f"  ({name}, z x {c:.3f}) Delta L({R} - polon) = {d.mean():+.4e} +- {d.std(ddof=1) / np.sqrt(len(d)):.1e} "
              f"(polon L {base:.4e}, rel {d.mean() / base:+.3f}) seeds {seeds}")
json.dump(out, open(os.path.join(HERE, f"slq_rescale_k{a.k}.json"), "w"), indent=1)
