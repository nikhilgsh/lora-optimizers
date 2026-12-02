"""Effective gain eps_eff = |Delta|_merged / |u|_merged (per LoRA pair) of the polon (delta 1e-4) and d8 (delta 1e-8) d-side
metrics on both rerun arms (polon_seed1/{polon,d8}) at steps 2000/4500/7000/8500, from eff_gain_{arm}_s{step}.json.
Columns, per state: lr(t); median over pairs of eps_eff/lr for the polon metric and the d8 metric at that state (one is the
arm's own metric, fitted to its realized step; the other is the swap, merged-Frobenius scales at the same per-pair lr);
ratio R = eps_eff(d8 metric)/eps_eff(polon metric), median over pairs and per module; median |u|_merged per metric.
# SPLIT: n/a, reads one realized step per state; selects nothing
usage: python eff_gain_table.py > eff_gain.log
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
print("arm   step  lr      | eps/lr polon-metric  d8-metric | R=d8/polon median [q10, q90] | |u|merged polon d8 | "
      "R by module")
for arm in ("polon", "d8"):
    for st in (2000, 4500, 7000, 8500):
        f = os.path.join(HERE, f"eff_gain_{arm}_s{st}.json")
        if not os.path.exists(f):
            print(f"{arm:5s} {st:5d} missing"); continue
        r = json.load(open(f))
        pol, d8 = (r["own"], r["swap"]) if arm == "polon" else (r["swap"], r["own"])
        ep, ed = np.array(pol["eps_eff"]), np.array(d8["eps_eff"])
        R = ed / ep
        mod = np.array(r["module"])
        bym = {m: float(np.median(R[mod == m])) for m in sorted(set(mod))}
        row = dict(arm=arm, step=st, lr=r["lr_now"], eps_lr_polon=float(np.median(ep / r["lr_now"])),
                   eps_lr_d8=float(np.median(ed / r["lr_now"])), R_med=float(np.median(R)),
                   R_q10=float(np.quantile(R, .1)), R_q90=float(np.quantile(R, .9)),
                   u_polon=float(np.median(pol["u_merged"])), u_d8=float(np.median(d8["u_merged"])), R_by_module=bym,
                   fit_resid_max=r["fit_resid_max"])
        out[f"{arm}_s{st}"] = row
        print(f"{arm:5s} {st:5d} {r['lr_now']:.4f} | {row['eps_lr_polon']:.4f} {row['eps_lr_d8']:.4f} | "
              f"{row['R_med']:.4f} [{row['R_q10']:.4f}, {row['R_q90']:.4f}] | {row['u_polon']:.4g} {row['u_d8']:.4g} | "
              + " ".join(f"{m[:4]} {v:.4f}" for m, v in bym.items()))
# cross-arm: each arm's own realized gain
for st in (2000, 4500, 7000, 8500):
    a, b = out.get(f"polon_s{st}"), out.get(f"d8_s{st}")
    if a and b:
        print(f"step {st}: own-metric eps/lr, d8 arm / polon arm = {b['eps_lr_d8'] / a['eps_lr_polon']:.4f}")
json.dump(out, open(os.path.join(HERE, "eff_gain.json"), "w"), indent=1)
print("EFF_GAIN_OK")
