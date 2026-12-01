import sys, math, numpy as np
sys.path.insert(0, "/tmp/thetaderiv"); sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")
import fam, nm, rot, pl
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
NTOK, T = 23456, 9000; Z = 1.5 * T * 4e-4
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith("s4500_cand|")})
rows = []
for sd in sides[::11]:
    tau = C[sd + "|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]; d = int(d)
    spec = tau[tau > 0].astype(np.float64)
    cT = r / NTOK; S = s_p * T / (2 * eta); K = 2 * S / (cT * math.sqrt(nm.NU))
    thd, _ = fam.theta_fam(spec, K, Z)
    p, _ = rot.fit_p(tau, d)
    thp, X = pl.theta_pl(trT, d, p, K, Z)
    th1, X1 = pl.theta_pl(trT, d, 1.0, K, Z)
    sens = {pp: pl.theta_pl(trT, d, pp, K, Z)[0] / th1 for pp in (0.7, 1.5)}
    if thd <= 0: print(sd, "no positive root at chi=1"); continue
    rows.append((thp / thd, th1 / thd, sens[0.7], sens[1.5], p, X1))
    print(f"{sd} d={d} p={p:.2f} PL(p)/disc {thp/thd:.2f}  PL(1)/disc {th1/thd:.2f}  θ(0.7)/θ(1) {sens[0.7]:.2f}  θ(1.5)/θ(1) {sens[1.5]:.2f}  X(p=1) {X1:.2f}", flush=True)
a = np.array(rows)
print("median:", np.nanmedian(a, 0), "min:", np.nanmin(a, 0), "max:", np.nanmax(a, 0))
