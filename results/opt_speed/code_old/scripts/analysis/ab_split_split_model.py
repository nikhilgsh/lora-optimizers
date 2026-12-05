"""Offline split model for results/ab_split (no GPU): per-pair signal/noise objective from the branch curvature run
(results/ab_split/curvature.json) and the omega probe (results/ab_split/probe_noise.json).

Per pair i, the merged step's branch energies at share w are E_A = (1-w) E_i, E_B = w E_i (E_i = the per_factor step's
total branch energy at the probe checkpoint). With omega_A, omega_B the signal fractions and c_A, c_B the GN curvatures
per unit squared norm:
    s_i(w) = sqrt(E_i) (sqrt(1-w) omega_A + sqrt(w) omega_B)             (signal)
    n_i(w) = E_i ((1-w) c_A + w c_B)                                       (curvature-weighted energy: noise cost)
    J(w)   = sum_i s_i - lam sum_i n_i,    Delta_loss(w) = -kappa (J(w) - J(w_pf))
lam is fixed by the tuned-scale condition (at the loss-optimal global step size the per_factor objective is stationary
in the scale m: d/dm [m s - lam m^2 n] = 0 at m = 1, so lam = s_pf / (2 n_pf)); kappa by the measured
balanced - per_factor loss gap at matched peak. Two split rules:
    equal-noise   w_i = c_A/(c_A + c_B)
    signal/noise  w_i = (omega_B/c_B)^2 / ((omega_A/c_A)^2 + (omega_B/c_B)^2)   (maximiser of s - lam n over free E_A, E_B)

    python scripts/analysis/ab_split_split_model.py [omega variant, default checkpointed_4] [curvature: mean|noise]
"""
from __future__ import annotations

import json
import math
import sys

from scipy.stats import pearsonr, spearmanr

D = "results/ab_split"
var = sys.argv[1] if len(sys.argv) > 1 else "checkpointed_4"
ckind = sys.argv[2] if len(sys.argv) > 2 else "mean"
cur = json.load(open(f"{D}/curvature.json"))
noise = {f"{r['momentum']}_{r['grad_accum']}": r for r in json.load(open(f"{D}/probe_noise.json"))}[var]
om = {p["name"]: p for p in noise["per_pair"]}
fin = json.load(open(f"{D}/final.json"))

rows = []
for p in cur["per_pair"]:
    o = om[p["name"]]
    cA, cB = (p["c_A"], p["c_B"]) if ckind == "mean" else (p["noise0_c_A"], p["noise0_c_B"])
    E = p["E_A"] + p["E_B"]
    rows.append(dict(name=p["name"], E=E, w_pf=p["E_B"] / E, cA=cA, cB=cB, oA=o["omega_A"], oB=o["omega_B"]))


def s(r, w):
    return math.sqrt(r["E"]) * (math.sqrt(1 - w) * r["oA"] + math.sqrt(w) * r["oB"])


def n(r, w):
    return r["E"] * ((1 - w) * r["cA"] + w * r["cB"])


def J(ws, lam):
    return sum(s(r, w) for r, w in zip(rows, ws)) - lam * sum(n(r, w) for r, w in zip(rows, ws))


w_pf = [r["w_pf"] for r in rows]
lam = sum(s(r, w) for r, w in zip(rows, w_pf)) / (2 * sum(n(r, w) for r, w in zip(rows, w_pf)))
w_eq = [r["cA"] / (r["cA"] + r["cB"]) for r in rows]
w_sn = [(r["oB"] / r["cB"]) ** 2 / ((r["oA"] / r["cA"]) ** 2 + (r["oB"] / r["cB"]) ** 2) for r in rows]
cA_tot = sum(r["E"] * r["cA"] for r in rows) / sum(r["E"] for r in rows)
cB_tot = sum(r["E"] * r["cB"] for r in rows) / sum(r["E"] for r in rows)
oA_m = sum(r["oA"] for r in rows) / len(rows)
oB_m = sum(r["oB"] for r in rows) / len(rows)
glob_eq = cA_tot / (cA_tot + cB_tot)
glob_sn = (oB_m / cB_tot) ** 2 / ((oA_m / cA_tot) ** 2 + (oB_m / cB_tot) ** 2)

J_pf = J(w_pf, lam)
dJ = lambda ws: J(ws, lam) - J_pf
out = {"omega_variant": var, "curvature": ckind, "lam": lam,
       "global_w_equal_noise": glob_eq, "global_w_signal_noise": glob_sn,
       "median_w_pf": sorted(w_pf)[len(w_pf) // 2]}
for tag, ws in (("eq", w_eq), ("sn", w_sn)):
    out[f"pearson_wpf_{tag}"] = pearsonr(w_pf, ws)[0]
    out[f"spearman_wpf_{tag}"] = spearmanr(w_pf, ws)[0]
    out[f"median_w_{tag}"] = sorted(ws)[len(ws) // 2]
arms = {"balanced": [0.5] * len(rows), "global_0.73": [0.73] * len(rows), "global_0.88": [0.88] * len(rows),
        f"global_eq({glob_eq:.3f})": [glob_eq] * len(rows), f"global_sn({glob_sn:.3f})": [glob_sn] * len(rows),
        "per_pair_eq": w_eq, "per_pair_sn": w_sn}
dJs = {k: dJ(v) for k, v in arms.items()}
# kappa from the measured balanced - per_factor gap (loss units per unit J) at each matched peak
for peak in ("hi", "mid"):
    gap = fin[f"bal_{peak}"]["eval_loss"] - fin[f"pf_{peak}"]["eval_loss"]
    kappa = -gap / dJs["balanced"] if dJs["balanced"] != 0 else float("nan")
    out[f"calib_{peak}"] = {"measured_bal_minus_pf": gap, "kappa": kappa,
                            "pred_gain_over_pf": {k: kappa * v for k, v in dJs.items()}}   # >0 = lower loss than pf
out["dJ_rel"] = {k: v / abs(J_pf) for k, v in dJs.items()}
print(json.dumps(out, indent=1))
json.dump(out, open(f"{D}/split_model_{var}_{ckind}.json", "w"), indent=1)
