"""NQM-floor prediction for polon's far tail (tau < theta0/9) at s4500, against the cross-fit b_tail of tail_xf.py.

Per direction j of a side (tail_xf.py <out>.npz, all d directions of that side's basis), nqm_floor.py's conventions:
  gam_j = s_p |y_j| / sqrt(sum_i y_i^2 (NU n_i + s2_i))   (merged-Frobenius normalisation, all d directions; y = v' Y v
          of polon's metric, delta 1e-4; n, s2 on the tau set [48,96))
  q1_j = tau_j N_TOK / r * gam_j                          (tau out of sample on [48,96))
  floor SNR_j = Var(kappa_s x)/n_s at t_s = 4500 from nqm_floor.recursion with q = m q1 (no signal), m = 56 (gate) and 1.
Also at each side's measured m_tail (pooled and median, from <out>.json when present).
Band floor = sum n_j SNR_j / sum n_j over the tail (as measured b = sum s2 / sum n). Measured b_tail on the fresh set
[96,192) (xf), its halves, and in sample [0,48).
# SPLIT: n/a, reads tail_xf.py outputs (tail selected on [48,96), b cross-fit on [96,192))
usage: python floor_read.py attn.npz [mlp.npz ...]"""
import json
import sys

import numpy as np

sys.path.insert(0, "/mnt/home/nghosh/lora/results/theta_pers_attrib")   # bootstrap: sibling script, not a package
from nqm_floor import N_TOK, NU, recursion  # noqa: E402

STEP, MS = 4500, (1.0, 56.0)
M_CONV = 23456 / N_TOK   # tail_xf.py: kappa = m tau 23456/r; nqm_floor: kappa = m tau N_TOK/r
rows, pooled = [], {k: [0.0, 0.0] for k in ("xf", "xf1", "xf2", "in", "tau")}
pf = {m: [0.0, 0.0] for m in MS}
pm = [0.0, 0.0]
for f in sys.argv[1:]:
    Z = np.load(f)
    keys = sorted({k.split("|")[0] for k in Z.files})
    meta = json.load(open(f.replace(".npz", ".json"))) if __import__("os").path.exists(f.replace(".npz", ".json")) else None
    for key in keys:
        g = lambda n: Z[f"{key}|{n}"]
        th0, s_p, d, tr, r, eta = g("sc")
        tau, y, tl = g("tau"), g("y_polon"), g("tail")
        n_t, s2_t = g("n_tau"), g("s2_tau")
        norm = np.sqrt((y ** 2 * (NU * np.maximum(n_t, 0) + np.maximum(s2_t, 0))).sum())
        gam = s_p * np.abs(y) / norm
        q1 = tau * N_TOK / r * gam
        ok = tl[(g("n_xf")[tl] > 0)]
        rec = {"side": key, "file": f, "d": int(d), "n_tail": int(len(tl)), "theta0": float(th0)}
        if meta:
            rec["module"] = meta["per_side"][key]["module"]
        for k in pooled:
            s2, n = g("s2_" + k)[tl].sum(), g("n_" + k)[tl].sum()
            rec["b_" + k] = float(s2 / n)
            pooled[k][0] += s2; pooled[k][1] += n
        nx = np.maximum(g("n_xf")[ok], 0)
        for m in MS:
            V, _ = recursion(m * q1[ok], STEP, float(eta), True)
            rec[f"floor_m{m:g}"] = float((nx * V).sum() / nx.sum())
            pf[m][0] += (nx * V).sum(); pf[m][1] += nx.sum()
        if meta and "m_tail_pooled" in meta["per_side"][key]:
            for lab in ("m_tail_pooled", "m_tail_med"):
                mm = meta["per_side"][key][lab]
                rec[lab] = mm
                if mm > 0:
                    V, _ = recursion(mm * M_CONV * q1[ok], STEP, float(eta), True)   # tail_xf m uses c_T = r/23456
                    rec["floor_" + lab] = float((nx * V).sum() / nx.sum())
                    if lab == "m_tail_pooled":
                        pm[0] += (nx * V).sum(); pm[1] += nx.sum()
        rec["y_ratio_d8_med"] = float(np.median(g("y_d8")[tl] / y[tl]))
        rows.append(rec)
        print(f"{key:5s} {rec.get('module', ''):10s} tail {rec['n_tail']:5d}/{rec['d']}: b_tail xf {rec['b_xf']:.3e} "
              f"(halves {rec['b_xf1']:.3e}, {rec['b_xf2']:.3e}) tau-set {rec['b_tau']:.3e} in {rec['b_in']:.3e} | "
              f"floor m56 {rec['floor_m56']:.3e} m1 {rec['floor_m1']:.3e} | xf/floor56 {rec['b_xf'] / rec['floor_m56']:.2f} "
              f"| m_tail pooled {rec.get('m_tail_pooled', float('nan')):.3g} med {rec.get('m_tail_med', float('nan')):.3g} floor@m_pooled "
              f"{rec.get('floor_m_tail_pooled', float('nan')):.3e} floor@m_med {rec.get('floor_m_tail_med', float('nan')):.3e} "
              f"| y_d8/y_polon med {rec['y_ratio_d8_med']:.1f}", flush=True)
P = {k: v[0] / v[1] for k, v in pooled.items()}
F = {m: v[0] / v[1] for m, v in pf.items()}
if pm[1]:
    print(f"POOLED floor at each side's measured m_tail (pooled): {pm[0] / pm[1]:.3e}; xf / that floor {P['xf'] / (pm[0] / pm[1]):.2f}")
print(f"POOLED tail: b xf {P['xf']:.3e} (halves {P['xf1']:.3e}, {P['xf2']:.3e}), tau-set {P['tau']:.3e}, in {P['in']:.3e} "
      f"| floor m56 {F[56.0]:.3e}, m1 {F[1.0]:.3e} | xf/floor56 {P['xf'] / F[56.0]:.2f}")
json.dump({"rows": rows, "pooled_b": P, "pooled_floor": {f"m{m:g}": v for m, v in F.items()},
           "pooled_floor_measured_m": pm[0] / pm[1] if pm[1] else None},
          open(sys.argv[1].rsplit("/", 1)[0] + "/floor_read" + ("_" + "_".join(x.rsplit("/", 1)[-1][:-4] for x in sys.argv[1:])) + ".json", "w"), indent=1)
print("FLOOR_READ_OK")
