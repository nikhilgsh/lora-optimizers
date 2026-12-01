"""Checks of tv_real.py kernels: (1) adjoint gradient vs central finite differences on a small side; (2) the cand
shape's final loss summed over ALL sides (own run, I_meas at sigma=1, noise) vs results/finalloss_eval/fl_s4500_cand.json."""
import json, sys
import numpy as np
sys.argv = ["tv_real.py", "4500", "cand", "a3", "--sides", ",".join(str(i) for i in range(224))]
sys.path.insert(0, "/mnt/home/nghosh/lora/results/theta_realcheck")  # bootstrap: import the sibling script's kernels
import tv_real as tv
sides, eta0 = tv.load_sides()
T = tv.T; tt = np.arange(T); sc = (1 - tt / T) / eta0
# (1) gradient check on a k_proj B side (d=512), K=3, random positive shape
sd = [s for s in sides if s["d"] == 512][0]
rng = np.random.default_rng(1)
K = 3; M = len(sd["h"]); blk = (tt * K // T).astype(np.int64)
Y = np.abs(sd["y_cand"])[:, None] * rng.uniform(0.5, 1.5, (M, K))
L, G, _ = tv.loss_grad(Y, blk, sc, sd["h"], sd["wS"], sd["wN"], tv.BETA, True)
errs = []
for _ in range(8):
    j, b = rng.integers(M), rng.integers(K)
    e = 1e-4 * Y[j, b]; Yp = Y.copy(); Ym = Y.copy(); Yp[j, b] += e; Ym[j, b] -= e
    fd = (tv.loss_grad(Yp, blk, sc, sd["h"], sd["wS"], sd["wN"], tv.BETA, False)[0]
          - tv.loss_grad(Ym, blk, sc, sd["h"], sd["wS"], sd["wN"], tv.BETA, False)[0]) / (2 * e)
    errs.append(abs(fd - G[j, b]) / (abs(G[j, b]) + 1e-30 * L))
print("grad check rel err max", max(errs), "values", [f"{x:.1e}" for x in errs])
# (2) cand total vs fl.py
LN = LS = 0.0
for sd in sides:
    yc = np.clip(sd["y_cand"], 0, None)
    yc = sd["s_p"] * yc / np.sqrt((sd["omega"] * yc * yc).sum())
    blk1 = np.zeros(T, np.int64)
    LN += tv.loss_grad(yc[:, None], blk1, sc, sd["h"], 0 * sd["wS"], sd["wN"], tv.BETA, False)[0]
    LS += tv.loss_grad(yc[:, None], blk1, sc, sd["h"], sd["wS"], 0 * sd["wN"], tv.BETA, False)[0]
r = json.load(open("/mnt/home/nghosh/lora/results/finalloss_eval/fl_s4500_cand.json"))["own"]["cand"]
print(f"noise L: mine {LN:.6e} fl.py {r['N'][-1]:.6e}; signal (I_meas): mine {LS:.6e} fl.py {r['I_meas'][-1]:.6e}")
print("CHECK_DONE")
