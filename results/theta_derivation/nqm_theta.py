"""theta_fam under the corrected signal law (theta_derivation.md §2.9). Time-varying NQM per direction of one side:
    kappa_j(t) = m tau_j s~(t) / c_T,  n_j(t) = tau_j s~(t),  s~(t) = s(t)/s(t_state)  (H(t) = s(t) H0, C ∝ H)
    step gain s_p(t) y_j, s_p(t) = s_p,peak eta(t), y = a/(tau+theta) normalized by nu sum tau y^2 = 1 (run's step norm)
    noise:  V <- V e^{-2r} + (s_p y)^2 n,  r = s_p y kappa  (continuum per step, block-exact), loss 1/2 kappa(T) V(T)
    signal: persistent, progress sum_t s_p(t) y_j b_j n_j(t)  (b = measured SNR; head tau >= 9 theta0 only)
    L(theta) = sum_j [-progress_j + 1/2 kappa_j(T) V_j(T)]
m = 56 (whole-network, results/theta_pers_attrib/nqm_read.log), c_T = r/32768 and theta0 = NM (15) as in link_L2,
s(t) = cumulative median dln trT (results/early_stats/summary.log, as nqm_floor.py). Tail (tau < theta0/9): zero or
its measured SNR. usage: python nqm_theta.py <state> <tail: 0|1> [stride]"""
import math, sys
import numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")   # bootstrap: NM helpers, not a package
import nm  # noqa: E402
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
Dm = np.load("/mnt/home/nghosh/lora/results/nonmyopic/diagmax_cache.npz", allow_pickle=True)
dmax = dict(zip(list(Dm["keys"]), list(Dm["vals"])))
NT, T, M, GAM, BL = 32768, 9000, 56.0, 0.5772156649, 30
B_HEAD = 2.5e-2
B_TAIL = {"s2000_cand": 2.1e-3, "s4500_cand": 1.98e-3, "s8500_cand": 1.91e-3}   # nqm_read.log u < 1/9, measured SNR per state
S_T = np.array([0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 4500, 6000, 7500, 8500, 9000])
S_LN = np.array([0, 0, .196, .280, .342, .390, .432, .451, .477, .580, .593, .604, .586, .586])
st, tail = sys.argv[1], int(sys.argv[2]); stride = int(sys.argv[3]) if len(sys.argv) > 3 else 1
t_state = int(st[1:5])
tb = np.arange(0, T, BL) + BL / 2
eta = 1 - tb / T
sl = np.interp(tb, S_T, S_LN); s_rel = np.exp(sl - np.interp(t_state, S_T, S_LN))
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith(st + "|")})[::stride]
LG = np.linspace(-8, 8, 49)           # theta = theta0 * 10^(LG/2)... grid in units of theta0, 10^-4 .. 10^4
res = {"arg": [], "dfloor": [], "did": [], "thr": [], "lid_minus_best": []}
for sd in sides:
    tau = C[sd + "|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, et = C[sd + "|sc"]; d = int(d)
    tau = tau[tau > 0].astype(np.float64); cT = r / NT; sp_peak = s_p / et
    th0 = cT / (s_p * T / (2 * et)) * math.sqrt(nm.NU * trT / (math.log(d) + GAM))
    b = np.where(tau >= 9 * th0, B_HEAD, 0.0)
    if tail: b = np.where(tau < th0 / 9, B_TAIL[st], b)
    ths = np.concatenate([th0 * 10.0 ** (LG / 2), [1e-4 * dmax[sd], 1e-8 * dmax[sd], np.inf]])
    Y = np.empty((len(ths), len(tau)))
    for i, th in enumerate(ths):
        y = np.ones_like(tau) if not np.isfinite(th) else 1 / (tau + th)
        Y[i] = y / math.sqrt(nm.NU * float((tau * y ** 2).sum()))
    V = np.zeros_like(Y); prog = np.zeros_like(Y)
    for k in range(len(tb)):
        g = sp_peak * eta[k] * Y
        n = tau * s_rel[k]; r_ = g * M * n / cT
        e2 = np.exp(-2 * np.minimum(r_, 50.0))
        geo = np.where(r_ > 1e-12, (1 - e2 ** BL) / np.maximum(1 - e2, 1e-300), BL)
        V = V * e2 ** BL + g ** 2 * n * geo
        prog += BL * g * b * n
    L = (-prog + 0.5 * M * tau * s_rel[-1] / cT * V).sum(1)
    ng = len(LG); i = int(np.argmin(L[:ng]))
    res["arg"].append(0 if i == 0 else (2 if i == ng - 1 else 1))
    res["thr"].append(ths[i] / th0)
    res["dfloor"].append(L[ng + 1] - L[ng]); res["did"].append(L[ng + 2] - L[ng])
    res["lid_minus_best"].append(L[ng + 2] - min(L[:ng].min(), L[ng:].min()))
a = np.array(res["arg"]); thr = np.array(res["thr"])
print(f"{st} tail={'signal' if tail else 'zero'} n={len(a)}: theta at lower grid edge {np.mean(a==0):.2f}, interior "
      f"{np.mean(a==1):.2f}, upper edge (-> identity) {np.mean(a==2):.2f}; interior theta/theta0 median "
      f"{np.median(thr[a==1]) if (a==1).any() else float('nan'):.3g}; identity minus best grid loss <= 0 on "
      f"{np.mean(np.array(res['lid_minus_best']) <= 1e-15):.2f} of sides")
print(f"   delta 1e-4 -> 1e-8: sum dL {np.sum(res['dfloor']):+.3e} (sides worse {np.mean(np.array(res['dfloor'])>0):.2f}); "
      f"identity minus delta 1e-4: sum dL {np.sum(res['did']):+.3e} (sides worse {np.mean(np.array(res['did'])>0):.2f})")
