"""Per-mode localization of the noise injection at step 2000 (the only state with saved steps projected on Ritz modes).
Realized per-mode injection = 1/2 z_k Var_t(x_k), x_k = v_k^T M^-1 Delta_t over the 40 saved steps 2001..2040
(results/flipflop/*_modes.pt; M = P_eff^1/2 with b_seq = 61.6 documents, so z is units-corrected).
Linear model: Var(x_k) = nu n_k with n_k = c z_k (C = cH, one c) or the measured n_k (results/gap_model/modenoise,
units-corrected in summary.json; Ritz pairs from a separate Lanczos at the same state, matched by rank).
Random-direction control: y_w = w^T M^-1 Delta, model nu n_rand (modenoise, n x sqrt(D)/D).
usage: python results/repair_noise/localize.py"""
import json
import numpy as np
import torch

R = "/mnt/home/nghosh/lora/results"
NU = 0.07063157894736836
D = json.load(open(f"{R}/trace_reconcile/doc_count_check.json"))["D_docs"]
C = {"cand": 5.591e-05, "l1": 5.673e-05}          # inputs.log, step 2000, corrected
S = json.load(open(f"{R}/gap_model/modenoise/summary.json"))
out = {}
for arm, run in (("cand", "lin_cand_lr0.12"), ("l1", "lin_cand_l1_lr0.12")):
    r = torch.load(f"{R}/flipflop/{run}_modes.pt", weights_only=False)
    z = np.array(r["z"]); x = r["x_direct"].numpy(); v = x.var(1)
    yr = r["y_random"].numpy(); v_rand = float(yr.var(1).mean())
    mn = torch.load(f"{R}/gap_model/modenoise/{run}_s2000.pt", weights_only=False)
    n_rand = float(np.mean(mn["n_rand"])) * np.sqrt(D) / D
    s = S[f"{arm}_2000"]; n_meas = np.array(s["c"]) * np.array(s["theta"])
    inj_real = 0.5 * z * v; inj_cH = 0.5 * NU * C[arm] * z ** 2; inj_nk = 0.5 * NU * n_meas[:20] * z
    ey2 = float((r["y_norm"].numpy() ** 2).mean())
    rec = dict(z=z.tolist(), var_real=v.tolist(), inj_real=inj_real.tolist(), inj_cH=inj_cH.tolist(), inj_nk=inj_nk.tolist(),
               var_rand_real=v_rand, var_rand_model=NU * n_rand, Ey2_real=ey2, Ey2_model=NU * r["trPCov"],
               top20_real=float(inj_real.sum()), top20_cH=float(inj_cH.sum()), top20_nk=float(inj_nk.sum()))
    out[arm] = rec
    print(f"\n{arm} step 2000: E|y|^2 real {ey2:.4e} vs nu tr(P Cov) {NU * r['trPCov']:.4e} ({ey2 / (NU * r['trPCov']):.2f}x); "
          f"random-direction Var real {v_rand:.2e} vs nu n_rand {NU * n_rand:.2e} ({v_rand / (NU * n_rand):.2f}x)")
    print(" k     z   Var_real   nu*c*z  nu*n_k   cH/real  nk/real   rms/rand")
    for k in range(20):
        print(f"{k + 1:2d} {z[k]:6.2f} {v[k]:.2e} {NU * C[arm] * z[k]:.2e} {NU * n_meas[k]:.2e} {NU * C[arm] * z[k] / v[k]:8.0f}"
              f" {NU * n_meas[k] / v[k]:8.0f} {np.sqrt(v[k] / v_rand):8.1f}")
    print(f"top-20 injection: realized {rec['top20_real']:.2e}; model C=cH {rec['top20_cH']:.2e} "
          f"({rec['top20_cH'] / rec['top20_real']:.0f}x); model measured n_k {rec['top20_nk']:.2e} "
          f"({rec['top20_nk'] / rec['top20_real']:.0f}x)")
json.dump(out, open(f"{R}/repair_noise/localize.json", "w"), indent=1)
print("LOCALIZE_OK")
