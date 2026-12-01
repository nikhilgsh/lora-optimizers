"""Hypothesis C (norm constraint projects noise out of the top modes), necessary-condition test from data on disk.
Polon (merged_fro_step, optim.py:1560): per side dA = W_A/||W_A||_F, dB = W_B/||W_B||_F, then one scalar s per pair.
Linearised: delta(Delta_s) = -(lr_s/||W_s||) (I - w_s w_sᵀ) delta W_s, so in Z space (y = M^-1 Delta, M block-diagonal
per side) the noise removed from mode k is  r_k = sum_{s,s'} x_ks x_ks' Cov(eps_s, eps_s'),  x_ks = v_ks · y_s (the
side-s part of the step's mode-k coordinate, x_k = sum_s x_ks), eps_s = w_sᵀ delta W_s / ||W_s|| (relative noise of
the pre-norm direction along itself; |eps| <= 1 for the linearisation to hold, rho_s^2 = Var eps_s).
For C to explain the suppression, r_k must reach the linear model's nu n_k (or nu c z_k). Bounds:
  fully correlated eps: r_k = rho^2 E x_k^2 <= E_t x_k^2  (realized, on disk);
  independent eps:      r_k = sum_s rho_s^2 x_ks^2 <= sum_s x_ks^2 =: S_k  (not on disk; needs per-side y_s).
So C needs S_k >= nu n_k, i.e. a per-side cancellation factor  S_k / E_t x_k^2 >= nu n_k / E_t x_k^2  at every step.
Under independent per-side signs E (sum_s x_ks)^2 = S_k (factor 1). Also reports the coherent share of the step
(mean over the 40 steps) from the 20 random directions.
usage: python results/repair_noise_C/necessary.py"""
import json
import numpy as np
import torch

R = "/mnt/home/nghosh/lora/results"
NU = 0.07063157894736836
C = {"cand": 5.591e-05, "l1": 5.673e-05}
S = json.load(open(f"{R}/gap_model/modenoise/summary.json"))
SS = json.load(open(f"{R}/repair_noise/side_spread.json"))
out = {}
for arm, run in (("cand", "lin_cand_lr0.12"), ("l1", "lin_cand_l1_lr0.12")):
    r = torch.load(f"{R}/flipflop/{run}_modes.pt", weights_only=False)
    x = r["x_direct"].numpy(); z = np.array(r["z"]); yr = r["y_random"].numpy(); yn = r["y_norm"].numpy()
    T = x.shape[1]
    var = x.var(1, ddof=1); mean2 = x.mean(1) ** 2; ex2 = (x ** 2).mean(1)
    n_meas = (np.array(S[f"{arm}_2000"]["c"]) * np.array(S[f"{arm}_2000"]["theta"]))[:20]
    need_nk = NU * n_meas; need_cH = NU * C[arm] * z
    canc_nk = need_nk / ex2; canc_cH = need_cH / ex2
    # coherent share of the whitened step: |mean_t y|^2 / E|y|^2 from random unit directions (scaled by D)
    rm2 = (yr.mean(1) ** 2 - yr.var(1, ddof=1) / T).mean(); re2 = (yr ** 2).mean()
    coh = float(rm2 / re2)
    # lag-1 autocorrelation of the mode coordinates and of random directions
    def ac1(a):
        a = a - a.mean(1, keepdims=True)
        return float(((a[:, 1:] * a[:, :-1]).sum(1) / (a ** 2).sum(1)).mean())
    pr = np.array(SS[run]["PR"])
    rec = dict(var=var.tolist(), mean2=mean2.tolist(), Ex2=ex2.tolist(), need_nk=need_nk.tolist(), need_cH=need_cH.tolist(),
               cancel_needed_nk=canc_nk.tolist(), cancel_needed_cH=canc_cH.tolist(), coherent_share_random=coh,
               ac1_modes=ac1(x), ac1_random=ac1(yr), Ey2=float((yn ** 2).mean()), side_PR=pr.tolist())
    out[arm] = rec
    print(f"\n{arm}: E|y|^2 {rec['Ey2']:.3e}; coherent share |mean y|^2/E|y|^2 (random dirs, bias-corrected) {coh:.3f}; "
          f"lag-1 autocorr modes {rec['ac1_modes']:.2f} random {rec['ac1_random']:.2f}")
    print(" k  side_PR  E_t x^2   mean^2    Var     nu*n_k   cancel_nk  cancel_cH")
    for k in range(20):
        print(f"{k + 1:2d} {pr[k]:7.1f} {ex2[k]:.2e} {mean2[k]:.2e} {var[k]:.2e} {need_nk[k]:.2e} {canc_nk[k]:9.0f} {canc_cH[k]:9.0f}")
    print(f"median cancellation needed: vs n_k {np.median(canc_nk):.0f}x, vs cH {np.median(canc_cH):.0f}x; "
          f"min {canc_nk.min():.1f}x / {canc_cH.min():.0f}x")
json.dump(out, open(f"{R}/repair_noise_C/necessary.json", "w"), indent=1)
print("NECESSARY_OK")
