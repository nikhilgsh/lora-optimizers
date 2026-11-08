"""Check of the theory agent's P1 (results/toy/theory/predictions.md) at eta*:
    t* - 1/2 = D/(2b) = nu F / (2 omega_eff T b) = nu tau_C / (2 omega_eff s_m T)
Inputs: the meanflow prediction (F = N_B + N_A floor, L_mean, Sbar, rate_B_med = per-step amplitude relaxation rate of the
median B-mode, so tau_C = 1/(2 rate_B_med) steps) and the stochastic toy (b = Q, D = -(a+b) = -f1, 2nd-half means).
nu = dlnF/dlnSbar and beta_p = -dL_mean/dlnSbar by centred differences on the meanflow ladder at the grid point nearest
the measured eta*. omega_eff = beta_p/(T D); s_m = (1-beta1)/(1+beta1).
Usage: python valid_p1.py <meanflow.json> <toy.json> <rank>"""
import json, sys
import numpy as np


def main(fm, ft, r):
    m, t = json.load(open(fm)), json.load(open(ft)); T = t["args"]["steps"]; sm = (1 - t["args"]["beta1"]) / (1 + t["args"]["beta1"])
    vm, vt = m["res"][r][str(T)], t["res"][r][str(T)]; lm, lt = np.array(m["lrs"]), np.array(t["lrs"])
    k = int(np.argmin(abs(np.log(lm / vt["eta_star"])))); j = int(np.argmin(abs(np.log(lt / lm[k]))))
    S = np.log(np.array(vm["Sbar"])); F = np.log(np.array(vm["N_B"]) + np.array(vm["N_A"])); Lm = np.array(vm["L_mean"])
    nu = (F[k + 1] - F[k - 1]) / (S[k + 1] - S[k - 1]); beta = -(Lm[k + 1] - Lm[k - 1]) / (S[k + 1] - S[k - 1])
    pq = vt["pq"]; K = pq["keys"]; s = np.array(pq["sum"])[:, 5:10].sum(1); n = s[:, K.index("n")]
    b, f1, P = s[j, K.index("Q")] / n[j], s[j, K.index("f1")] / n[j], s[j, K.index("P")] / n[j]
    D = -f1; om = beta / (T * D); tau = 1 / (2 * vm["rate_B_med"][k])
    print(f"r{r} eta={lm[k]:.3g} (toy eta*={vt['eta_star']:.3g}): t*-1/2 measured={P / (2 * b) - 0.5:.3f}  D/2b={D / (2 * b):.3f}"
          f"  nu tau_C/(2 omega s_m T)={nu * tau / (2 * om * sm * T):.3f} | nu={nu:.2f} tau_C={tau:.1f} steps omega_eff={om:.2f}"
          f" lambda_C/lambda_T = T/tau_C = {T / tau:.0f}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
