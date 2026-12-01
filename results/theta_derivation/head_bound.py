"""Bound on the head signal premise (theta_derivation.md §2.9), cand s4500 spectra, every third side (A and B mixed).
(a) Realized loss drop: train loss at step 10 to eval loss at step 9000, results/long_pair/lin_cand_lr0.12.out.
(b) Linear never-consumed progress of the head (tau >= 9 theta0, b = 2.5e-2) at the run's own metric (proxy theta =
    1e-4 max T_jj): sum_t s_p(t) y_j b tau_j, summed over sides and scaled by 3 for the stride.
(c) Saturating (tracking) head: the measured head mean gradient g^2 = b n is a lag behind a minimum that moves at a
    rate proportional to the step size, so lag = g/kappa is constant in time and the lag loss is g^2/(2 kappa) =
    b c_T/(2 m_s) per direction at the run's gain, scaling as (y_run/y)^2 for another gain. Reservoir = sum over head.
usage: python head_bound.py"""
import json, math, sys
import numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")   # bootstrap: NM helpers, not a package
import nm  # noqa: E402
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
Dm = np.load("/mnt/home/nghosh/lora/results/nonmyopic/diagmax_cache.npz", allow_pickle=True)
dmax = dict(zip(list(Dm["keys"]), list(Dm["vals"])))
NT, T, GAM, BH = 32768, 9000, 0.5772156649, 2.5e-2
tr = ev = None
for line in open("/mnt/home/nghosh/lora/results/long_pair/lin_cand_lr0.12.out"):
    if not line.startswith("{"):
        continue
    d = json.loads(line)
    if d.get("event") == "train_step" and tr is None:
        tr = (d["step"], d["train_loss"])
    if d.get("event") == "eval" and d["step"] == 9000:
        ev = d["eval_loss"]
print(f"(a) realized drop: train loss {tr[1]:.4f} at step {tr[0]} -> eval {ev:.4f} at 9000: {tr[1] - ev:.3f} nats")
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith("s4500_cand|")})[::3]
prog = res1 = res56 = 0.0; nh = 0
for sd in sides:
    tau = C[sd + "|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]
    tau = tau[tau > 0].astype(np.float64); cT = r / NT; S = s_p * T / (2 * eta)
    th0 = cT / S * math.sqrt(nm.NU * trT / (math.log(int(d)) + GAM))
    y = 1 / (tau + 1e-4 * dmax[sd]); y /= math.sqrt(nm.NU * float((tau * y ** 2).sum()))
    h = tau >= 9 * th0; nh += int(h.sum())
    prog += float((S * y[h] * BH * tau[h]).sum())
    res1 += BH * cT / 2 * h.sum(); res56 += BH * cT / (2 * 56) * h.sum()
k = len(sides) and 224 / len(sides)
print(f"(b) linear never-consumed head progress at the run's metric: {prog * k:.3g} nats over the run ({nh * k:.0f} head directions)")
print(f"(c) tracking-lag reservoir at the run's gain: {res1 * k:.3g} nats with own-side curvature (m_s=1), {res56 * k:.3g} with m_s=56")
print("HEAD_BOUND_OK")
