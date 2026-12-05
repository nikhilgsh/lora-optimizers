"""Link-by-link test of sstar_rank_invariance.md (3)-(5) on results/toy/rank_chain.

At a fixed S shared by all ranks (grid point nearest the geometric mean of the per-rank S_F*, per seed):
  F        = L_T - L_drain                      floor (drained weights as mean-path stand-in)
  R3       = F / ((S/4) N_drain)                eq. (3) holds with a rank-free factor if R3 is rank-free
  slope_m  = -dL_drain/dlnS (central difference) mean-path progress per unit ln S
  lam      = slope_m / m_drain                  eq. (4): lambda rank-free (B1')
  nu       = dlnF/dlnS, kappa = -dln(L_drain - L0)/dlnS is not identifiable without L0, so kappa+nu is taken from
             the optimum condition instead: at S*, slope_m = nu F, and eq. (5) predicts e(S*) = e(m/N)/(kappa+nu).
Rank exponents: least-squares slope of log quantity on log r, mean +- s.e. over 3 seeds."""
import json
import math

import numpy as np

root = "/mnt/home/nghosh/lora/results/toy/rank_chain"
ranks = [4, 8, 16, 32, 64]
ex = lambda v: float(np.polyfit(np.log(ranks), np.log(np.abs(v)), 1)[0])
sign_ok = lambda v: np.all(np.array(v) > 0)

for k in (4, 0):
    for b in ("16", "1024"):
        acc = {q: [] for q in ("S*", "m_it", "m_dr", "N_it", "N_dr", "m/N_it", "m/N_dr", "F", "R3", "slope", "lam", "nu")}
        lvl = {q: [] for q in ("R3", "lam", "nu")}
        bad = 0
        for s in range(3):
            d = json.load(open(f"{root}/k{k}_seed{s}.json")); Sg = np.array(d["S_grid"]); rows = d["batches"][b]["rows"]
            Sstar = np.array([rows[str(r)]["SF_star"] for r in ranks])
            i = int(np.argmin(np.abs(np.log(Sg) - np.log(Sstar).mean())))
            S = Sg[i]; h = math.log(Sg[i + 1] / Sg[i - 1])
            P = lambda q, j: np.array([rows[str(r)]["per_S"][q][j] for r in ranks])
            F = P("L_T", i) - P("L_drain", i)
            Ndr, Nit, mdr, mit = P("N_drain", i), P("N", i), P("m_drain", i), P("m", i)
            slope = -(P("L_drain", i + 1) - P("L_drain", i - 1)) / h
            Fp, Fm = P("L_T", i + 1) - P("L_drain", i + 1), P("L_T", i - 1) - P("L_drain", i - 1)
            nu = np.log(np.abs(Fp) / np.abs(Fm)) / h
            R3 = F / (S / 4 * Ndr); lam = slope / mdr
            if not (sign_ok(F) and sign_ok(slope) and sign_ok(mdr) and sign_ok(Ndr)):
                bad += 1
            for q, v in (("S*", Sstar), ("m_it", mit), ("m_dr", mdr), ("N_it", Nit), ("N_dr", Ndr), ("m/N_it", mit / Nit),
                         ("m/N_dr", mdr / Ndr), ("F", F), ("R3", R3), ("slope", slope), ("lam", lam)):
                acc[q].append(ex(v))
            acc["nu"].append(float(np.polyfit(np.log(ranks), nu, 1)[0]))
            lvl["R3"].append(R3); lvl["lam"].append(lam); lvl["nu"].append(nu)
        print(f"\n=== k={'iso' if k == 0 else k} batch {b}  (seeds with a non-positive F/slope/m/N at fixed S: {bad}/3)")
        for q, v in acc.items():
            v = np.array(v)
            print(f"  e({q:7s}) = {v.mean():+.3f} +- {v.std(ddof=1) / np.sqrt(3):.3f}   seeds {np.round(v, 2)}")
        for q in ("R3", "lam", "nu"):
            print(f"  level {q:4s} by rank (seed mean): {np.round(np.mean(lvl[q], 0), 3)}")
        e_mN = np.mean(acc["m/N_dr"]); e_S = np.mean(acc["S*"])
        print(f"  eq.(5): e(m/N_drain) / e(S*) = {e_mN / e_S:+.2f}   (note: kappa+nu ~ 2-3 on the real model; sign must be +)")
