import sys, math, numpy as np
sys.path.insert(0, "/tmp/thetaderiv"); sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")
import fam, nm
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
NTOK, T = 23456, 9000; Z = 1.5 * T * 4e-4; zh = fam.z_head(Z)
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith("s4500_cand|")})
chis, rows = [], []
rhos = [0.1, 0.3, 1.0, 3.0, 10.0]
for i, sd in enumerate(sides):
    tau = C[sd + "|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]
    spec = tau[tau > 0].astype(np.float64); cT = r / NTOK; S = s_p * T / (2 * eta)
    K = 2 * S / (cT * math.sqrt(nm.NU))
    chis.append(zh * math.sqrt((1 / spec).sum()) / K)
    if i % 3 == 0:
        th = [fam.theta_fam_rho(spec, K, Z, rh) for rh in rhos]
        rows.append(th)
chis = np.array(chis)
print(f"χ* (ρ=1, Z={Z}, z_h={zh:.2f}): median {np.median(chis):.1f} q10 {np.quantile(chis,0.1):.2f} q90 {np.quantile(chis,0.9):.1f}  share χ*<56 {np.mean(chis<56):.2f}  share χ*<1 {np.mean(chis<1):.2f}  n={len(chis)}")
A = np.array(rows); ok = (A > 0).all(1) & np.isfinite(A).all(1)
L = np.log(A[ok]); lr = np.log(rhos)
for a, b in zip(range(4), range(1, 5)):
    e = (L[:, b] - L[:, a]) / (lr[b] - lr[a])
    print(f"e_ρ on [{rhos[a]},{rhos[b]}]: median {np.median(e):.3f} q10 {np.quantile(e,0.1):.3f} q90 {np.quantile(e,0.9):.3f}")
print("θ(ρ)/θ(1) median:", [f"{np.median(A[ok][:, k] / A[ok][:, 2]):.3f}" for k in range(5)], "n", ok.sum(), "zero shares", (A == 0).mean(0).round(2).tolist())
